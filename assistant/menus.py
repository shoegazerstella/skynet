"""Menu bar commands such as "new folder" or "zoom in", for assist.py and hands_free.py.

No model is needed: the words must be exactly the name of one enabled menu item. The menus may be in another
language than the spoken English, so the English name comes from the app's own translations or, for a few
standard commands, from the keyboard shortcut. The Apple menu (restart, log out...) is never used.
"""
from __future__ import annotations

import plistlib
import re
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

from mac_ui import UIError

ATTRS = ["AXRole", "AXTitle", "AXEnabled", "AXChildren", "AXMenuItemCmdChar", "AXMenuItemCmdModifiers"]
FINDER = "/System/Library/CoreServices/Finder.app"      # common words such as "back", for apps without them
APPKIT = "/System/Library/Frameworks/AppKit.framework"
FOLDERS = "/System/Library/CoreServices/SystemFolderLocalizations"      # Downloads, Desktop...
BROWSERS = ("com.apple.safari", "com.google.chrome", "com.microsoft.edgemac", "com.brave.browser", "org.mozilla.firefox",
            "com.vivaldi.vivaldi", "org.chromium.chromium")
# Modifiers as Accessibility gives them: 0 = Command, 1 = Shift + Command, 2 = Option + Command.
SHORTCUTS = {"save": ("S", 0), "undo": ("Z", 0), "redo": ("Z", 1), "cut": ("X", 0), "copy": ("C", 0),
             "paste": ("V", 0), "select all": ("A", 0), "zoom in": ("+", 0), "zoom out": ("-", 0)}
BROWSER_SHORTCUTS = {"new tab": ("T", 0), "close tab": ("W", 0), "new window": ("N", 0), "close window": ("W", 1),
                     "reload": ("R", 0), "back": ("[", 0), "forward": ("]", 0), "find": ("F", 0), "print": ("P", 0),
                     "reopen closed tab": ("T", 1), "reopen last closed tab": ("T", 1), "new private window": ("N", 1),
                     "new incognito window": ("N", 1), "actual size": ("0", 0)}
SAME = {"refresh": "reload", "reload page": "reload", "refresh page": "reload", "go back": "back",
        "go forward": "forward", "minimise": "minimize", "minimize window": "minimize", "full screen": "enter full screen",
        "go full screen": "enter full screen", "preferences": "settings"}
FILLER = {"a", "an", "the", "my", "please", "now", "this"}
LEAD = re.compile(r"^(?:(?:click|press|tap|choose|select|pick)(?: on)?|open|create|make|add|do|(?:show|view)(?: me)?(?: it| them| files| items)?(?= as )) ")
TAIL = re.compile(r" (?:menu item|menu command|command|menu|option)$")


def norm(text):
    text = re.sub(r"[^\w\s%@+-]", " ", text.casefold().replace("…", " ").replace("’", " ").replace("'", " "))
    return " ".join(w for w in text.split() if w not in FILLER)


def phrases(task):
    """The names a task may mean, the most literal first."""
    text = TAIL.sub("", norm(task))
    out = []
    for p in (text, LEAD.sub("", text, count=1)):
        for q in (p, SAME.get(p)):
            if q and q not in out:
                out.append(q)
    return out


def _load(path):
    try:
        data = plistlib.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, plistlib.InvalidFileException):
        return {}


@lru_cache(maxsize=32)
def translations(bundle, language):
    """{local text: English texts} from the text files inside an app or framework."""
    out = {}

    def add(english, local):
        for key, text in local.items():
            en = english.get(key, key)
            if isinstance(text, str) and isinstance(en, str) and len(text) < 80:
                out.setdefault(norm(text), set()).add(norm(en))
    root = Path(bundle)
    folder = next((f for f in (root / "Contents" / "Resources", root / "Resources") if f.is_dir()), root)
    for f in folder.glob("*.loctable"):
        data = _load(f)
        add(data.get("en") or {}, data.get(language) or {})
    for f in folder.glob(f"{language}.lproj/*.strings"):
        english = next((t for t in (_load(folder / f"{x}.lproj" / f.name) for x in ("en", "Base", "English")) if t), {})
        add(english, _load(f))
    return out


def english_names(title, tables, app_names):
    """English names for a menu title, always including the title itself."""
    title, app_names = norm(title), [norm(n) for n in app_names if n]
    found = {title}
    for table in tables:
        found |= table.get(title, set())
        for name in app_names:                       # "Nascondi Note" comes from "Nascondi %@"
            if name and name in title:
                found |= {e.replace("%@", name) for e in table.get(title.replace(name, "%@"), ())}
    for name in app_names:                           # "new finder window" is also "new window"
        found |= {" ".join(e.replace(name, " ").split()) for e in list(found) if name in e.split()}
    return {e for e in found if e}


def match(task, items, tables=(), app_names=(), bundle="", enabled=True):
    """The one item that a task names, or None. Items have path, enabled, char and mods."""
    wanted = phrases(task)
    keys = {**SHORTCUTS, **(BROWSER_SHORTCUTS if bundle.lower().startswith(BROWSERS) else {})}
    live = [i for i in items if i["enabled"] == enabled]
    names = []
    for i in live:
        own = english_names(i["path"][-1], tables, app_names)
        if len(i["path"]) > 2:                       # "sort by name": the submenu and the item
            own |= {f"{p} {n}" for p in english_names(i["path"][-2], tables, app_names) for n in own}
        names.append(own)
    for w in wanted:
        hits = [(i, w) for i, own in zip(live, names) if w in own]
        if not hits and w in keys:
            char, mods = keys[w]
            chars = ("+", "=") if char == "+" else (char,)
            hits = [(i, w) for i in live if i["char"] in chars and i["mods"] == mods][:1]
        if len({tuple(i["path"]) for i, _ in hits}) == 1:
            return {**hits[0][0], "english": hits[0][1]}
        if hits:
            return None                              # two different items: do not guess
    return None


def read(pid, seconds=1.5, most=2500):
    """All menu items without a submenu, the main ones first. Leaves out the Apple menu."""
    import ApplicationServices as AS

    def attributes(element):
        err, v = AS.AXUIElementCopyMultipleAttributeValues(element, ATTRS, 0, None)
        return None if err or v is None else dict(zip(ATTRS, v))

    def children(a):
        kids = a["AXChildren"]
        return list(kids) if hasattr(kids, "count") and not isinstance(kids, str) else []
    app = AS.AXUIElementCreateApplication(pid)
    AS.AXUIElementSetMessagingTimeout(app, 1.0)
    err, bar = AS.AXUIElementCopyAttributeValue(app, "AXMenuBar", None)
    top = attributes(bar) if not err and bar else None
    if not top:
        return []
    todo, items, end = deque((k, ()) for k in children(top)[1:]), [], time.time() + seconds
    while todo and len(items) < most and time.time() < end:
        element, path = todo.popleft()
        a = attributes(element)
        if not a:
            continue
        if a["AXRole"] in ("AXMenuBarItem", "AXMenuItem"):
            if not isinstance(a["AXTitle"], str) or not a["AXTitle"].strip():
                continue
            path = (*path, a["AXTitle"])
        kids = children(a)
        if kids:
            todo.extend((k, path) for k in kids)
        elif a["AXRole"] == "AXMenuItem":
            char, mods = a["AXMenuItemCmdChar"], a["AXMenuItemCmdModifiers"]
            items.append({"path": path, "enabled": a["AXEnabled"] is True, "ax": element,
                          "char": char.upper() if isinstance(char, str) else None,
                          "mods": int(mods) if isinstance(mods, (int, float)) else None})
    return items


def app_texts(window):
    """(translation tables, names of the app) for the app of a window."""
    from AppKit import NSBundle, NSRunningApplication
    app = NSRunningApplication.runningApplicationWithProcessIdentifier_(window["pid"])
    path = str(app.bundleURL().path()) if app and app.bundleURL() else None
    tables, names = [], [window["app"]]
    if path:
        names.append(Path(path).stem)
        chosen = NSBundle.preferredLocalizationsFromArray_(NSBundle.bundleWithPath_(APPKIT).localizations())
        language = str(chosen[0]) if chosen else "en"
        if not language.startswith("en"):
            tables = [translations(path, language), translations(APPKIT, language), translations(FOLDERS, language),
                      translations(FINDER, language)]
    return tables, names


def find(task, window):
    """The menu item of the window's app that a task names, or None. It may be disabled: see "enabled"."""
    items, texts = read(window["pid"]), app_texts(window)
    if not items:
        print(f"The menus of {window['app']} could not be read.")
    return next((m for on in (True, False) if (m := match(task, items, *texts, window["bundle"] or "", on))), None)


def usable(item, window, only):
    """The item when it can be chosen. A disabled one is an error if `only` the menus can answer, else None."""
    if not item or item["enabled"]:
        return item
    if only:
        raise UIError(f"“{shown(item)}” is not available in {window['app']} right now.")
    return None


DIGITS = "zero one two three four five six seven eight nine".split()


def named(task, nodes, tables=(), app_names=()):
    """The elements of a window whose name is exactly what the task says, in English or in the local language."""
    tail = re.compile(r" (?:button|folder|tab|link|icon|field|checkbox|item|row|section)$")
    wanted = {q for p in phrases(task) for q in (p, tail.sub("", p))}
    for p in list(wanted):                           # speech gives "seven", the key of a calculator is "7"
        word = p.removeprefix("the ").removeprefix("number ")
        if word in DIGITS:
            wanted.add(str(DIGITS.index(word)))
    out = []
    for n in nodes:
        texts = {n.get(k) for k in ("name", "description", "value")}
        if any(wanted & english_names(t, tables, app_names) for t in texts if isinstance(t, str) and 0 < len(t) < 80):
            out.append(n)
    return out


def shown(item):
    return " > ".join((item["path"][0], item["path"][-1]))


def press(window, item):
    """Choose the item, after checking that it is still the same and enabled."""
    import ApplicationServices as AS
    import mac_ui as ui
    if ui.blocked(window["bundle"]):
        raise ui.UIError("This app is on the never-act list.")
    ui.bring_forward(window)
    err, v = AS.AXUIElementCopyMultipleAttributeValues(item["ax"], ["AXTitle", "AXEnabled"], 0, None)
    if err or not v or v[0] != item["path"][-1] or v[1] is not True:
        raise ui.UIError("The menu changed. Nothing was done.")
    err = AS.AXUIElementPerformAction(item["ax"], "AXPress")
    if err == -25204:                                # usual when the command opens a dialog and waits for it
        return f"chose {shown(item)}, but the app did not answer: check that it worked"
    if err:
        raise ui.UIError(f"The app reported error {err}. The command may or may not have worked.")
    return f"chose {shown(item)}"
