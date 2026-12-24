"""Simple commands that need no model: "scroll down", "close Safari" and "open Downloads". Used by hands_free.py through assist.py."""
from __future__ import annotations

import re
import time
from pathlib import Path

from mac_ui import UIError, blocked, run_open
from open_app import ALIASES, _key, installed_apps

SCROLL = re.compile(r"(?:scroll\s+|page\s+|go\s+(?=(?:all the way\s+)?(?:to\s+)))(?:(?:all the way|a bit|a little|a lot|more)\s+)?(?:to\s+)?(?:the\s+)?"
                    r"(up|down|top|bottom)\b(.*)", re.I)
CLOSE = re.compile(r"(?:close|quit|exit)\s+(?:the\s+)?(.+?)(?:\s+(?:app|application))?(?:\s+please)?", re.I)

FOLDER = re.compile(r"(open|go to|show|show me|click|click on|select)\s+(?:the\s+|my\s+)?(.+?)(\s+folder)?(?:\s+please)?", re.I)
FOLDERS = {"downloads": "~/Downloads", "download": "~/Downloads", "documents": "~/Documents", "desktop": "~/Desktop",
           "pictures": "~/Pictures", "movies": "~/Movies", "music": "~/Music", "applications": "/Applications",
           "home": "~"}
# Keyboard shortcuts of the Go menu, the same in every language: (key, modifiers as in menus.py).
GO_MENU = {"~/Downloads": ("L", 2), "~/Documents": ("O", 1), "~/Desktop": ("D", 1), "/Applications": ("A", 1),
           "~": ("H", 1)}


def folder(task, in_finder=False):
    """(name, path) for one of the standard folders, or None. "Click Downloads" counts only in the Finder."""
    m = FOLDER.fullmatch(task.strip().rstrip(".!? "))
    if not m or _key(m[2]) not in FOLDERS or m[1].lower().startswith(("click", "select")) and not in_finder:
        return None
    return m[2], str(Path(FOLDERS[_key(m[2])]).expanduser())


def open_folder(name, path):
    """Through the Go menu of the Finder where possible: opening the path needs one more permission from macOS."""
    import ApplicationServices as AS
    import menus
    from AppKit import NSRunningApplication
    shortcut = GO_MENU.get(path.replace(str(Path.home()), "~"))
    finder = NSRunningApplication.runningApplicationsWithBundleIdentifier_("com.apple.finder")
    if shortcut and finder:
        run_open("-b", "com.apple.finder")
        time.sleep(0.3)
        for item in menus.read(finder[0].processIdentifier()):
            if (item["char"], item["mods"]) == shortcut and item["enabled"]:
                if AS.AXUIElementPerformAction(item["ax"], "AXPress") in (0, -25204):
                    return f"opened the folder {name}"
    run_open(path)
    return f"opened the folder {name}"


def scroll_pages(task):
    """Pages to scroll, negative for down; None when the task is not a scroll."""
    m = SCROLL.fullmatch(task.strip().rstrip(".!? "))
    if not m or len(m[2].split()) > 5:
        return None
    way, text = m[1].lower(), task.lower()
    size = 40 if way in ("top", "bottom") or "all the way" in text else 0.3 if re.search(r"a (?:bit|little)", text) \
        else 2 if "a lot" in text else 0.8
    return size if way in ("up", "top") else -size


def app_to_close(task, apps=None):
    """The app in "close NAME" or "quit NAME", or None."""
    m = CLOSE.fullmatch(task.strip().rstrip(".!? "))
    if not m:
        return None
    apps = installed_apps() if apps is None else apps
    return apps.get(_key(m[1])) or apps.get(ALIASES.get(_key(m[1]), ""))


def close_app(app):
    """Ask the app to quit, as its Quit command does: it can still ask about unsaved work."""
    from AppKit import NSRunningApplication
    shown, bundle, _ = app
    if blocked(bundle):
        raise UIError(f"{shown} is on the never-act list. Close it yourself.")
    running = NSRunningApplication.runningApplicationsWithBundleIdentifier_(bundle)
    if not running:
        raise UIError(f"{shown} is not open.")
    for r in running:
        r.terminate()
    for _ in range(20):
        time.sleep(0.1)
        if all(r.isTerminated() for r in running):
            return f"closed {shown}"
    return f"asked {shown} to close: it may be asking you something"


def scroll(window, pages):
    """Scroll at the center of the window. The pointer goes there for a moment and comes back."""
    import ApplicationServices as AS
    import Quartz
    if blocked(window["bundle"]):
        raise UIError("This app is on the never-act list.")
    x0, y0, x1, y1 = window["box"]
    point, home = ((x0 + x1) / 2, y0 + 0.45 * (y1 - y0)), Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
    err, hit = AS.AXUIElementCopyElementAtPosition(AS.AXUIElementCreateSystemWide(), *point, None)
    if not err and hit and AS.AXUIElementGetPid(hit, None)[1] != window["pid"]:
        raise UIError("Something is covering the window. Nothing was scrolled.")
    steps, total = (12, pages * (y1 - y0)) if abs(pages) < 10 else (30, pages * 1000)
    try:
        Quartz.CGWarpMouseCursorPosition(point)
        time.sleep(0.05)
        for _ in range(steps):
            e = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 1, round(total / steps))
            Quartz.CGEventSetLocation(e, point)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, e)
            time.sleep(0.015)
        time.sleep(0.1)
    finally:
        Quartz.CGWarpMouseCursorPosition(home)
    return "scrolled " + ("up" if pages > 0 else "down")
