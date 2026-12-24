"""What Skynet asks when it does not understand, and what the answer means. Used by assist.py and hands_free.py.

The model can only answer with a letter, so the sentences are written here. The choices come from the names in the
window that look like the request, and from the elements the model found most likely.
"""
from __future__ import annotations

import re
import subprocess
from difflib import SequenceMatcher
from functools import lru_cache

import menus

LIKELY = 0.05          # a letter below this is not worth proposing
MOST = 3               # choices in one question
NO = re.compile(r"(?:no|nope|none|neither|nothing|cancel|never ?mind|forget it)(?: of (?:them|these|those))?(?: thanks| thank you)?")
YES = ("yes", "yeah", "yep", "ok", "okay", "that one")
NUMBERS = (("1", "one", "first"), ("2", "two", "second", "to", "too"), ("3", "three", "third"))
AROUND = re.compile(r"^(?:yes |the |number |option )+| (?:one|please|button|folder|tab|link)$")
PLAY = re.compile(r"(?:play|riproduci)\b", re.I)
# Words that turn a command around: two names that differ in one of these are never alike.
OPPOSITES = [set(p.split()) for p in ("on off", "show hide", "open close", "start stop", "play pause", "in out", "up down",
                                      "next previous", "back forward", "left right", "enable disable", "lock unlock", "add remove",
                                      "expand collapse", "first last", "all none", "accept decline", "accept reject",
                                      "allow deny", "connect disconnect", "import export", "undo redo")]
NOT = {"not", "don", "never", "without", "no"}
PREFIX = ("un", "dis", "de", "non", "in", "re")
CLEAR, AHEAD = 0.7, 0.2      # a name this much like the request, and this far from the next one, needs no model
PLAIN = {"play", "riproduci", "by", "di", "click", "press", "tap", "open", "select", "choose", "pick", "show", "find", "on", "in", "to", "of", "for", "and",
         "button", "folder", "tab", "link", "icon", "field", "it", "that", "me", "one", "go", "with"}
HELP = ("I can click what you see, open and close apps, use menu commands, scroll and search the web. "
        "For example, say: open Safari.")


def name_of(node):
    """The name to propose. Not the value: a field may hold private text, and this is said aloud."""
    for v in (node.get("name"), node.get("description")):
        if isinstance(v, str) and v.strip():
            return " ".join(v.split())[:40]
    return None


def contrary(asked, words):
    """True when one text may be the opposite of the other, as "mute" and "unmute"."""
    a, b = set(asked), set(words)
    if bool(a & NOT) != bool(b & NOT):
        return True
    if any((a & p) and (b & p) and not a & b & p for p in OPPOSITES):
        return True
    return any(x == p + y or y == p + x for x in a - b for y in b - a for p in PREFIX)


def aloud(node):
    """What may be said of an element. The content of a field is private, so it is only written on the panel."""
    if node.get("role") == "AXStaticText" and isinstance(node.get("value"), str) and node["value"].strip():
        return node["value"].strip()[:40]
    return name_of(node) or "this element"


def likeness(task, name):
    """0 to 1: how much a name looks like what was asked, also when a word was misheard. 0 for the opposite."""
    if contrary(menus.norm(task).split(), menus.norm(name).split()):
        return 0.0
    asked = [w for w in menus.norm(task).split() if w not in PLAIN]
    words = [w for w in menus.norm(name).split() if w not in PLAIN]
    if not asked or not words:
        return 0.0

    def best(w):
        score = max(SequenceMatcher(None, w, x).ratio() for x in words)
        return score if score >= 0.75 and len(w) > 2 or score == 1 else 0.0
    return sum(map(best, asked)) / max(len(asked), len(words))


def score(task, item, tables, app_names):
    name = name_of(item["node"])
    return max(likeness(task, n) for n in menus.english_names(name, tables, app_names) or {name}) if name else 0.0


def clear(task, items, tables=(), app_names=()):
    """(elements, likeness) for the one name that is clearly meant although a word differs, or ([], 0).

    "play X" counts only for buttons that say play: the title of a song opens its page.
    """
    play = bool(PLAY.match(task.strip()))
    best = {}
    for i in items:
        name = name_of(i["node"])
        if name and (not play or PLAY.match(name)):
            best.setdefault(menus.norm(name), (score(task, i, tables, app_names), []))[1].append(i)
    order = sorted(best.values(), key=lambda b: -b[0])
    if not order or order[0][0] < CLEAR or order[1:] and order[0][0] - order[1][0] < AHEAD:
        return [], 0.0
    return order[0][1], order[0][0]


def options(task, items, ranked, tables=(), app_names=()):
    """Up to three elements to propose, with different names. `ranked`: (element, probability) from the model."""
    alike = []
    for i in items:
        like = score(task, i, tables, app_names)
        if like >= 0.3:
            alike.append((like, i))
    alike = [i for _, i in sorted(alike, key=lambda x: -x[0])[:2]]
    out, seen = [], set()
    for i in alike + [i for i, p in ranked if p >= LIKELY]:
        name = name_of(i["node"])
        if name and menus.norm(name) not in seen and len(out) < MOST:
            seen.add(menus.norm(name))
            out.append((name, i))
    return out


def ask(problem, choices=(), retry=True):
    """A question. `choices`: (name, action). With `retry`, another name is a new try."""
    choices = list(choices)
    if choices:
        listed = [f"{n} {name}" for n, (name, _) in enumerate(choices, 1)]
        text = f"{problem} Did you mean " + ", ".join(listed[:-1]) + (" or " if listed[1:] else "") + listed[-1] + "?"
    else:
        text = problem + (" What is written on it?" if retry else "")
    return {"question": text, "options": choices, "retry": retry}


def reply(text, question):
    """What an answer means: ("no", None), ("option", action), ("retry", new task) or (None, None)."""
    said = " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())
    if NO.fullmatch(said):
        return "no", None
    choices = question["options"]
    if len(choices) == 1 and said in YES:
        return "option", choices[0][1]
    short = menus.LEAD.sub("", said)
    bare = short
    while AROUND.search(bare) and AROUND.sub("", bare):
        bare = AROUND.sub("", bare)
    names = [menus.norm(name) for name, _ in choices]
    for wanted in (menus.norm(short), menus.norm(bare)):
        if names.count(wanted) == 1:                 # the whole name wins over a number: "1" may be a key
            return "option", choices[names.index(wanted)][1]
    for (_, action), words in zip(choices, NUMBERS):
        if bare in words:
            return "option", action
    words = set(menus.norm(bare).split())
    hits = [n for n, name in enumerate(names) if words and words <= set(name.split())]
    if len(hits) == 1:
        return "option", choices[hits[0]][1]
    if question["retry"] and said and len(said.split()) <= 4 and said not in YES:
        return "retry", f"click {text.strip().rstrip('.!? ')}"
    return None, None


@lru_cache(maxsize=1)
def english_voice():
    """An English voice: the Mac's own may be in another language."""
    try:
        listed = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    names = re.findall(r"^(.+?)\s+en_[A-Z]{2}\s", listed, re.M)
    return next((n for good in ("Samantha", "Daniel") for n in names if n.startswith(good)), names[0] if names else None)


def speak(text):
    """Start saying a text with the voice of the Mac, offline. Returns the process."""
    voice = english_voice()
    p = subprocess.Popen(["say", *(["-v", voice] if voice else [])], stdin=subprocess.PIPE, text=True)
    try:
        p.stdin.write(re.sub(r"[“”]", "", text))
        p.stdin.close()
    except BrokenPipeError:
        pass
    return p
