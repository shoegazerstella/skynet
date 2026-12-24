"""Hands-free mode of assist.py (--voice): it keeps listening and acts without asking each time.

Moving the mouse takes over at once: nothing more is done and the microphone goes off, until you click
Resume on the panel above the Dock. The panel also has a Stop button. It asks first, with a Confirm button, only
when the task or the element has a risky word such as delete, send or buy.
"""
from __future__ import annotations

import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import dialog

HERE = Path(__file__).resolve().parent
COUNTDOWN = 1.2       # seconds to stop an action by moving the mouse
UNSURE = 0.7          # below this it asks first: on the test set 7 of 10 answers between 50% and 70% were right
GUESS = 0.5           # below this nothing is clicked
ASK_SECONDS = 8       # then the answer is no
READ_SECONDS = 0.6    # a click on Confirm sooner than this is ignored
GRACE = 1.5           # after a resume, time to let go of the mouse
MOVED = 12            # points; less is a bump of the table
REPLY_SECONDS = 15    # to answer a question, after it was said
STALE = 6             # seconds; an older phrase is dropped
VERBS = ("open launch start click press tap push select choose pick search find go show hide close play pause switch "
         "turn toggle expand collapse enable disable save export import refresh reload add create new delete remove "
         "scroll page google look send copy paste share edit zoom sort view download print undo redo mute unmute next previous back").split()
# Other words for the same verbs. The model was trained with the common ones.
SAID = (("play", r"reproduce|listen to|put on"), ("click", r"hit"), ("show", r"display"), ("open", r"visit"))
# Words that start only menu commands. They never reach the model, which would have to guess an element.
MENU_VERBS = "cut minimize minimise enter exit quit duplicate rename empty get move reopen revert replace full actual".split()
SINGLE = "save undo redo copy paste cut print refresh reload minimize minimise".split()
POLITE = re.compile(r"^(?:(?:hey|hi|ok|okay|please|now|and|then|can you|could you|skynet|sky net)\b[\s,.]*)+", re.I)
AGAIN = re.compile(r"(?:do (?:it|that) )?(?:again|once more)|repeat(?: that| it)?", re.I)
# Talk that is not a command gets an answer only when it is for Skynet, or sounds like a request.
CALLED = re.compile(r"\W*(?:(?:hey|hi|ok|okay)\W+)?(?:skynet|sky net)\b|\W*what can (?:you do|i say)\W*$"
                    r"|\W*(?:please|can you|could you)\s+\w+", re.I)
STOP = re.compile(r"(?:stop|wait|pause|stop listening)[.!]?", re.I)


def command(text):
    """The phrase as a task, "stop", or None when it does not sound like a command."""
    rest = POLITE.sub("", text.strip())
    for verb, others in SAID:
        rest = re.sub(rf"^(?:{others})\b", verb, rest, flags=re.I)
    if STOP.fullmatch(rest):
        return "stop"
    first = re.match(r"[a-z]+", rest.lower())
    if re.sub(r"[^a-z]", "", rest.lower()) in SINGLE:
        return rest
    inside = re.match(r"(?:on|in)\s+(?:\S+\s+){1,4}?(?:%s)\s" % "|".join(VERBS + MENU_VERBS), rest + " ", re.I)
    if inside:                                       # "on Safari, new tab"
        return rest
    return rest if first and first[0] in VERBS + MENU_VERBS and len(rest.split()) > 1 else None


def menu_only(task):
    """True when only a menu command may answer: single words, and words such as "minimize"."""
    words = re.findall(r"[a-z]+", task.lower())
    return len(words) == 1 or words[:1] != [] and words[0] in MENU_VERBS


class Taken(Exception):
    """The person took over."""


class Mouse:
    def __init__(self, where=None):
        if where is None:
            import Quartz

            def where():
                p = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
                return p.x, p.y
        self.where = where
        self.rest()

    def rest(self):
        """Take the present position as the resting one."""
        self.home = self.where()

    def moved(self):
        return math.dist(self.home, self.where()) > MOVED


class Child:
    """A helper process: its lines go to `events` as (kind, line, time). It ends when its stdin closes."""

    def __init__(self, args, kind, events):
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.closed = False

        def read():
            for line in self.p.stdout:
                line = line.rstrip("\n")
                # The close button of the panel is like typing q.
                events.put(("keys", "q", time.time()) if line == "QUIT" else (kind, line, time.time()))
            if not self.closed:
                events.put((kind, "ENDED", time.time()))
        threading.Thread(target=read, daemon=True).start()

    def write(self, line):
        try:
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass

    def close(self):
        self.closed = True
        try:
            self.p.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()


def read_keyboard(events):
    """Typed lines. Uses os.read, so a waiting thread cannot block the exit."""
    rest = b""
    while True:
        try:
            data = os.read(0, 4096)
        except OSError:
            data = b""
        if not data:
            events.put(("keys", "q", time.time()))
            return
        *lines, rest = (rest + data).split(b"\n")
        for line in lines:
            events.put(("keys", line.decode(errors="replace").strip(), time.time()))


class HandsFree:
    """`prepare(task)` returns None, a question from dialog.py, or an action: a dict with text, sure, frame (a context
    manager) and act()."""

    def __init__(self, prepare, events, mouse, show, microphone, test_mode=False, log=print, sleep=time.sleep,
                 quote=lambda text: None, say=None):
        self.prepare, self.events, self.mouse, self.show = prepare, events, mouse, show
        self.microphone, self.test_mode, self.log, self.sleep = microphone, test_mode, log, sleep
        self.quote = quote                           # shows what is being said
        self.mic = None
        self.later = []                              # phrases said while busy
        self.say = say                               # starts saying a text and returns the process; None is silent
        self.talk = None
        self.question, self.until = None, 0          # the open question, and when it expires
        self.retrying = False                        # the task is an answer, so do not ask forever
        self.last = None                             # for "again"

    # ---- states
    def listen(self):
        if self.mic is None:
            self.show("working", "Starting the microphone…")
            self.mic = self.microphone()
        if self.question:
            self.until = time.time() + REPLY_SECONDS
            self.show("question", self.question["question"])
        else:
            self.show("listening", "Listening…")

    # ---- talking
    def tell(self, text):
        """Say it without waiting. The microphone is deaf meanwhile, or Skynet would hear itself."""
        self.hush()
        if self.say and self.mic:
            self.mic.write("MUTE")
            self.talk = self.say(text)

    def hush(self, stop=True):
        """Listen again once the voice has finished, or at once with `stop`."""
        if not self.talk or not stop and self.talk.poll() is None:
            return
        if self.talk.poll() is None:
            self.talk.terminate()
        self.talk.wait()
        self.talk = None
        self.until = time.time() + REPLY_SECONDS
        if self.mic:
            self.mic.write("LISTEN")

    def wonder(self, question):
        """Write and say a question, and keep it open. listen() shows it."""
        self.log(f"Skynet: {question['question']}")
        self.question = question
        self.tell(question["question"])

    def answered(self, text):
        """The task in an answer to the open question, "" for a no, or None when it is not an answer."""
        if not self.question:
            return None
        kind, value = dialog.reply(text, self.question)
        if not kind or kind == "retry" and command(text):
            return None
        self.question, self.retrying = None, kind == "retry"
        self.log(f'Heard: "{text}"')
        if kind == "no":
            self.log("Nothing was done.")
            self.listen()
            return ""
        return value

    def pause(self, why):
        self.hush()
        if self.mic:
            self.mic.close()
            self.mic = None
        self.log(f"Paused: {why}. The microphone is off. Click Resume to go on.")
        self.show("paused", "Paused · mic off")
        while True:
            kind, line, _ = self.events.get()
            if kind == "panel" and line == "ENDED" or kind == "keys" and line.lower() == "q":
                raise EOFError
            if kind == "panel" and line == "GO" or kind == "keys":
                break
        self.show("working", "Let go of the mouse…")
        self.sleep(GRACE)
        self.later.clear()
        while not self.events.empty():
            self.events.get()
        self.mouse.rest()
        self.listen()
        return line if kind == "keys" and line else None

    def watch(self, seconds):
        """Wait, and stop at once if the person takes over."""
        end = time.time() + seconds
        while True:
            self.hush(stop=False)
            if self.mouse.moved():
                raise Taken("you moved the mouse")
            try:
                kind, line, when = self.events.get_nowait()
            except queue.Empty:
                pass
            else:
                if kind == "speech" and line.startswith("TEXT ") and command(line[5:]) == "stop":
                    raise Taken("you said stop")
                if kind == "speech" and not line.startswith("PART "):
                    self.later.append((kind, line, when))
                if kind == "panel" and line != "GO":
                    raise Taken("you pressed Stop")
                if kind == "keys":
                    raise EOFError if line.lower() == "q" else Taken("you typed something")
            if time.time() >= end:
                return
            self.sleep(0.03)

    def ask(self, text, aloud=None):
        """True only after a click on Confirm. The mouse may move meanwhile. `aloud` is what to say instead of the text."""
        shown = time.time()
        self.show("confirm", f"{text}?")
        self.tell(f"{aloud or text}? Press Confirm.")
        while time.time() < shown + ASK_SECONDS:
            self.hush(stop=False)
            try:
                kind, line, when = self.events.get(timeout=0.1)
            except queue.Empty:
                continue
            if kind == "panel" and line == "GO":
                if when < shown + READ_SECONDS:      # Confirm appears where Stop was: too early to be an answer
                    continue
                return True
            if kind == "panel":
                raise Taken("you pressed Stop")
            if kind == "keys" and line.lower() == "q":
                raise EOFError
            if kind == "keys" or kind == "speech" and line.startswith("TEXT ") and command(line[5:]) == "stop":
                return False
        return False

    # ---- one task
    def do(self, task):
        """`task` is what was asked, or the action chosen in answer to a question."""
        self.hush()
        self.question = None
        if isinstance(task, dict):
            action = task
        else:
            self.last = task
            self.quote(task)
            self.show("working", "Looking for it…")
            action = self.prepare(task) or dialog.ask("I did not find that.", retry=False)
            self.watch(0)
        if "question" in action:
            if self.retrying:
                action = {**action, "retry": False}
            self.wonder(action)
            return
        with action["frame"]:
            if self.test_mode:
                self.show("acting", f"Test mode · would do: {action['text']}")
                self.watch(3)
                self.log("Test mode is on, so nothing was done. For real actions: Stop, untick Test mode, Start.")
                return
            if action["sure"]:
                self.show("acting", f"{action['text']} · move the mouse to stop")
                self.watch(action.get("wait", COUNTDOWN))
            elif not self.ask(action["text"], action.get("aloud")):
                self.log("Not confirmed. Nothing was done.")
                self.mouse.rest()
                return
        done = action["act"]()
        self.log(f"Done: {done}.")
        self.show("done", f"Done: {action['text']}")
        if not action["sure"]:
            self.sleep(GRACE)                        # the hand is still on the mouse after confirming
        self.mouse.rest()                            # our own click may have moved the pointer

    def run(self, errors):
        task = None
        try:
            self.listen()
            self.mouse.rest()
            while True:
                try:
                    if self.mouse.moved():
                        raise Taken("you moved the mouse")
                    if not task:                     # also after a "no", which is an empty task
                        task = self.next_task()
                    if task:
                        current, task = task, None
                        self.do(current)
                        self.retrying = False
                        self.listen()
                except Taken as e:
                    self.retrying = False
                    task = self.typed(self.pause(e))
                except errors as e:
                    self.retrying = False
                    self.log(f"Stopped: {e}")
                    self.show("working", str(e)[:90])
                    self.tell(re.split(r"(?<=[.!?]) ", str(e))[0])      # the first sentence is enough
                    self.sleep(2)
                    self.listen()
        except EOFError:
            self.log("Stopped.")
        finally:
            self.hush()
            if self.mic:
                self.mic.close()

    def typed(self, line):
        """A typed line: an answer, "again", or a task."""
        if not line:
            return None
        found = self.answered(line)
        return found if found is not None else self.last if AGAIN.fullmatch(line) else line

    def next_task(self):
        self.hush(stop=False)
        if self.question and not self.talk and time.time() > self.until:
            self.question = None
            self.listen()
        try:
            kind, line, when = self.later.pop(0) if self.later else self.events.get(timeout=0.05)
        except queue.Empty:
            return None
        if kind == "keys":
            if line.lower() == "q":
                raise EOFError
            return self.typed(line)
        if kind == "panel":
            if line == "ENDED":
                raise EOFError
            if line == "GO":
                return None
            raise Taken("you pressed Stop")
        if line == "ENDED":
            self.mic.close()
            self.mic = None
            raise Taken("the microphone stopped")
        if line.startswith("PART "):
            self.quote(line[5:])
            self.show("hearing", "Hearing you…")
            return None
        if not line.startswith("TEXT ") or time.time() - when > STALE:
            return None
        text = line[5:]
        task = command(text)
        if task == "stop":
            raise Taken("you said stop")
        answer = self.answered(text)
        if answer is not None:
            return answer
        if self.last and AGAIN.fullmatch(POLITE.sub("", text).strip(" .!?")):
            task = self.last
        self.log(f'Heard: "{text}"' + ("" if task else "  (not a command, ignored)"))
        if not task and CALLED.match(text):
            self.quote(text)
            self.wonder(dialog.ask(dialog.HELP, retry=False))
            self.listen()
        elif not task and not self.question:
            self.quote(text)
            self.show("listening", "Not a command")
        return task


def run(prepare, errors, test_mode, quiet=False):
    import voice
    voice.build()
    events = queue.Queue()
    panel = Child([sys.executable, str(HERE / "panel.py")], "panel", events)
    threading.Thread(target=read_keyboard, args=(events,), daemon=True).start()
    print("\nHands-free. Say a command, for example \"open Safari\" or \"click Downloads\".\n"
          "Move the mouse to take over, click Resume to go on, say \"stop\" to pause.", flush=True)
    try:
        HandsFree(prepare, events, Mouse(), lambda state, text: panel.write(f"{state}\t{text}"),
                  lambda: Child([str(voice.BINARY), "--stream", "en-US"], "speech", events), test_mode,
                  quote=lambda text: panel.write(f"quote\t{text}"), say=None if quiet else dialog.speak).run(errors)
    finally:
        panel.close()
