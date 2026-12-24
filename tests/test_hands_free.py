import contextlib
import queue
import sys
import time
from pathlib import Path

import pytest

import hands_free as hf


class Rig:
    """The real loop with a pretend mouse, microphone and label."""

    def __init__(self, action=None, test_mode=False, on_show=None):
        self.events, self.pos, self.done, self.states, self.mics = queue.Queue(), [0, 0], [], [], 0
        self.on_show = on_show or (lambda rig, state, text: None)
        rig = self

        class Mic:
            def __init__(self): rig.mics += 1
            def close(self): rig.mics -= 1

        def show(state, text):
            self.states.append(state)
            self.on_show(self, state, text)
        make = action or (lambda task: {"text": task, "sure": True, "frame": contextlib.nullcontext(),
                                        "act": lambda: self.done.append(task) or "ok"})
        self.loop = hf.HandsFree(make, self.events, hf.Mouse(lambda: tuple(self.pos)), show, Mic, test_mode,
                                 log=lambda s: None, sleep=lambda s: time.sleep(min(s, 0.002)))

    def put(self, kind, line):
        self.events.put((kind, line, time.time()))

    def run(self, *phrases):
        for p in phrases:
            self.put("speech", "TEXT " + p)
        self.loop.run((ValueError,))
        assert self.mics == 0                      # the microphone is never left on
        return self


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(hf, "COUNTDOWN", 0.05)
    monkeypatch.setattr(hf, "ASK_SECONDS", 0.3)
    monkeypatch.setattr(hf, "READ_SECONDS", 0)
    monkeypatch.setattr(hf, "REPLY_SECONDS", 0.3)


def quit_when(state, times=1):
    def on_show(rig, now, text):
        if rig.states.count(state) > times and now == state:
            rig.put("keys", "q")
    return on_show


@pytest.mark.parametrize("text,task", [
    ("Hey, open Safari", "open Safari"), ("Skynet, click Downloads", "click Downloads"), ("Stop.", "stop"),
    ("so then I told him", None), ("I will open the door", None), ("open", None), ("", None)])
def test_command(text, task):
    assert hf.command(text) == task


def test_acts_without_asking_and_ignores_chatter():
    rig = Rig(on_show=quit_when("listening", 2)).run("nice weather today", "open Safari")
    assert rig.done == ["open Safari"] and "confirm" not in rig.states


def test_mouse_during_countdown_stops_the_action_and_the_microphone():
    mics = []

    def on_show(rig, state, text):
        if state == "acting":
            rig.pos[0] += 50
        if state == "paused":
            mics.append(rig.mics)
            rig.put("keys", "q")
    assert Rig(on_show=on_show).run("open Safari").done == [] and mics == [0]


def test_mouse_while_thinking_stops_too():
    def think(task):
        rig.pos[1] += 50
        return {"text": task, "sure": True, "frame": contextlib.nullcontext(), "act": lambda: rig.done.append(1)}
    rig = Rig(think, on_show=lambda r, s, t: r.put("keys", "q") if s == "paused" else None)
    assert rig.run("open Safari").done == []


def test_click_on_label_resumes_but_speech_does_not():
    def on_show(rig, state, text):
        if state == "acting" and rig.states.count("acting") == 1:
            rig.pos[0] += 50
        elif state == "paused":
            rig.put("speech", "TEXT open Mail")    # said while paused: must be ignored
            rig.put("panel", "GO")
        elif state == "listening" and rig.states.count("paused") == 1:
            if rig.states.count("listening") == 2:
                rig.put("speech", "TEXT open Notes")
            else:
                rig.put("keys", "q")
    assert Rig(on_show=on_show).run("open Safari").done == ["open Notes"]


@pytest.mark.parametrize("click,done", [(True, [1]), (False, [])])
def test_unsure_action_needs_a_click(click, done):
    def unsure(task):
        return {"text": task, "sure": False, "frame": contextlib.nullcontext(), "act": lambda: rig.done.append(1)}

    def on_show(r, state, text):
        if state == "confirm":
            r.pos[0] += 200                         # going to the label is not a takeover
            r.put("speech", "TEXT yes")             # a voice is not a confirmation
            if click:
                r.put("panel", "GO")
        quit_when("listening")(r, state, text)
    rig = Rig(unsure, on_show=on_show)
    assert rig.run("delete everything").done == done


def test_saying_stop_and_test_mode():
    def stop(rig, state, text):
        if state == "acting":
            rig.put("speech", "TEXT Stop.")
        if state == "paused":
            rig.put("keys", "q")
    assert Rig(on_show=stop).run("open Safari").done == []
    assert Rig(test_mode=True, on_show=lambda r, s, t: r.put("keys", "q") if s == "acting" else None).run(
        "open Safari").done == []


def test_errors_do_not_end_the_loop():
    def fail(task):
        raise ValueError("no window")
    assert Rig(fail, on_show=quit_when("listening")).run("click Save").done == []


def test_a_phrase_said_while_busy_is_kept():
    def on_show(rig, state, text):
        if state == "acting" and rig.states.count("acting") == 1:
            rig.put("speech", "TEXT open Notes")
        quit_when("listening", 2)(rig, state, text)
    assert Rig(on_show=on_show).run("open Safari").done == ["open Safari", "open Notes"]


def test_stop_button_and_only_go_resumes():
    def on_show(rig, state, text):
        if state == "acting":
            rig.put("panel", "STOP")
        if state == "paused":
            rig.put("panel", "STOP")                # a second press must not resume
            rig.put("keys", "q")
    rig = Rig(on_show=on_show).run("open Safari")
    assert rig.done == [] and rig.states[-1] == "paused"


def test_live_text_is_shown_but_never_acted_on():
    seen = []
    rig = Rig(on_show=lambda r, s, t: r.put("keys", "q") if s == "hearing" else None)
    rig.loop.quote = seen.append
    rig.put("speech", "PART open Saf")
    rig.run()
    assert seen == ["open Saf"] and rig.done == []


def test_panel_never_outlives_its_parent():
    import subprocess
    import sys
    import time
    code = ("import subprocess, sys, time; p = subprocess.Popen([sys.executable, sys.argv[1]], stdin=subprocess.PIPE);"
            "print(p.pid, flush=True); time.sleep(60)")
    panel = str(Path(hf.__file__).with_name("panel.py"))
    parent = subprocess.Popen([sys.executable, "-c", code, panel], stdout=subprocess.PIPE, text=True)
    pid = parent.stdout.readline().strip()
    time.sleep(1.5)
    alive = lambda: subprocess.run(["ps", "-p", pid], capture_output=True).returncode == 0
    assert alive()
    parent.kill()                                   # as when Skynet is closed: no chance to say goodbye
    parent.wait()
    time.sleep(0.5)
    assert not alive()


def test_close_button_ends_everything():
    import queue
    import sys
    import time
    events = queue.Queue()
    child = hf.Child([sys.executable, "-c", "print('QUIT')"], "panel", events)
    assert events.get(timeout=10)[:2] == ("keys", "q")
    child.close()


def test_confirm_pressed_too_early_is_ignored(monkeypatch):
    monkeypatch.setattr(hf, "READ_SECONDS", 0.1)
    rig = Rig()
    rig.put("panel", "GO")
    assert rig.loop.ask("Click “Delete”") is False
    rig.events.put(("panel", "GO", time.time() + 0.15))
    assert rig.loop.ask("Click “Delete”") is True
