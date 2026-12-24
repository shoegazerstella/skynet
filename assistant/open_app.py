"""Opens an installed app from a command such as "open Safari". Used by assist.py and hands_free.py.

No model is needed: the name must be exactly the name of an installed app, in English or in the Mac's language.
"""
from __future__ import annotations

import plistlib
import re
from pathlib import Path

from mac_ui import UIError, blocked, run_open

FOLDERS = ("/Applications", "/Applications/Utilities", "/System/Applications", "/System/Applications/Utilities",
           "/System/Cryptexes/App/System/Applications", "~/Applications")
EXTRA = ("/System/Library/CoreServices/Finder.app",)
ALIASES = {"chrome": "google chrome", "vs code": "visual studio code", "vscode": "visual studio code",
           "word": "microsoft word", "excel": "microsoft excel", "powerpoint": "microsoft powerpoint"}
COMMAND = re.compile(r"(?:(?:hey|hi|ok|okay|please|can you|could you|skynet)[\s,]+)*(?:open|launch|start)(?: up)?\s+"
                     r"(?:the\s+)?(.+?)(?:\s+(?:app|application))?(?:[\s,]+please)?", re.IGNORECASE)


def _key(name):
    return " ".join(name.casefold().split())


def wanted_name(task):
    """The name in "open NAME", or None when the task is something else."""
    m = COMMAND.fullmatch(task.strip().rstrip(".!? "))
    return m[1] if m else None


def installed_apps():
    """{name: (shown name, bundle id, path)}, with both the English and the local name of each app."""
    from Foundation import NSFileManager
    found = {}
    paths = [p for f in FOLDERS for p in sorted(Path(f).expanduser().glob("*.app"))] + [Path(p) for p in EXTRA]
    for path in paths:
        try:
            info = plistlib.loads((path / "Contents" / "Info.plist").read_bytes())
        except (OSError, ValueError, plistlib.InvalidFileException):
            continue
        shown = str(NSFileManager.defaultManager().displayNameAtPath_(str(path))).removesuffix(".app")
        app = (shown, info.get("CFBundleIdentifier"), str(path))
        for name in (path.stem, shown, info.get("CFBundleDisplayName"), info.get("CFBundleName")):
            if isinstance(name, str) and name:
                found.setdefault(_key(name), app)
    return found


def find_app(task, apps=None):
    """The app a task asks to open, or None. Then the task is about the window, as usual."""
    name = wanted_name(task)
    if not name:
        return None
    apps = installed_apps() if apps is None else apps
    key = _key(name)
    return apps.get(key) or apps.get(ALIASES.get(key, ""))


def open_app(app):
    shown, bundle, path = app
    if blocked(bundle):
        raise UIError(f"{shown} is on the never-act list. Open it yourself.")
    run_open(path)
