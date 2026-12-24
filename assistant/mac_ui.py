"""Read, photograph and click macOS windows. Used only by assist.py.

`click()` is the only code that clicks, and `open_app.open_app()` the only code that opens apps. assist.py calls
them after a confirmation, and hands_free.py also alone, unless the action looks risky or the person takes over.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import ApplicationServices as AS
import Quartz
from AppKit import NSRunningApplication, NSWorkspace
from PIL import Image

ATTRS = ["AXRole", "AXTitle", "AXDescription", "AXValue", "AXRoleDescription", "AXSubrole",
         "AXPosition", "AXSize", "AXEnabled", "AXChildren"]
# Never act in these: shells, passwords, system permissions, Claude, and our own app (it holds the confirm button).
BLOCKED = ("com.apple.terminal", "com.googlecode.iterm2", "com.mitchellh.ghostty", "dev.warp.", "net.kovidgoyal.kitty",
           "org.alacritty", "com.apple.systempreferences", "com.apple.keychainaccess", "com.apple.passwords",
           "com.apple.securityagent", "com.apple.loginwindow", "com.1password", "com.agilebits.", "com.bitwarden.",
           "com.lastpass.", "com.dashlane.", "org.keepassxc.", "me.proton.pass", "com.github.wez.wezterm", "co.zeit.hyper",
           "org.tabby", "com.apple.scripteditor", "com.apple.automator", "com.anthropic.", "local.skyfall.")


class UIError(RuntimeError):
    pass


def blocked(bundle_id):
    return not bundle_id or bundle_id.lower().startswith(BLOCKED)      # an unknown app is never used


def check_permissions():
    missing = []
    if not AS.AXIsProcessTrusted():
        missing.append("System & App Protection Override (called Accessibility before macOS 27)")
    if not Quartz.CGPreflightScreenCaptureAccess():
        missing.append("Screen & System Audio Recording")
    if missing:
        raise UIError("Missing permission: " + " and ".join(missing) + ". Open System Settings > Privacy & Security, "
                      "allow the app you run this from (for example Terminal), then quit and reopen that app.")


def run_open(*args):
    """The `open` command. It can wait forever for a macOS permission question, so it has a time limit."""
    try:
        r = subprocess.run(["open", *args], capture_output=True, text=True, timeout=8)
    except subprocess.TimeoutExpired:
        raise UIError("macOS did not open it. It may be asking you something: look for a dialog.")
    if r.returncode:
        raise UIError(f"macOS could not open it: {r.stderr.strip()}")


def _ancestors():
    """This process and its parents, so the terminal we run in is never picked as the target."""
    pids, pid = set(), os.getpid()
    while pid > 1 and pid not in pids:
        pids.add(pid)
        out = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        pid = int(out) if out else 0
    return pids


def windows():
    """Normal on-screen windows, front to back."""
    opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    out = []
    for w in Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []:
        b = w["kCGWindowBounds"]
        if w.get("kCGWindowLayer") != 0 or b["Width"] < 120 or b["Height"] < 80 or not w.get("kCGWindowAlpha", 1):
            continue
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(w["kCGWindowOwnerPID"])
        out.append({"id": int(w["kCGWindowNumber"]), "pid": int(w["kCGWindowOwnerPID"]),
                    "app": w.get("kCGWindowOwnerName", "?"), "bundle": app.bundleIdentifier() if app else None,
                    "box": (b["X"], b["Y"], b["X"] + b["Width"], b["Y"] + b["Height"])})
    return out


def pick_window(app=None):
    """The front window of `app`, or the first window behind the terminal we run in."""
    mine = _ancestors()
    for w in windows():
        if app:
            if app.lower() not in (w["app"].lower(), (w["bundle"] or "").lower()):
                continue
        elif w["pid"] in mine or blocked(w["bundle"]):
            continue
        if blocked(w["bundle"]):
            raise UIError(f"{w['app']} is on the never-act list, or macOS cannot identify it.")
        return w
    raise UIError(f"No open window found for {app}." if app else "No usable window found. Open an app first, for example say \"open Finder\". Claude, terminals, password apps and System Settings are never used.")


def bring_forward(window):
    """Put the window's app in front, so the person sees what is about to happen. Returns its front window."""
    front = NSWorkspace.sharedWorkspace().frontmostApplication()
    if not window["bundle"] or (front and front.processIdentifier() == window["pid"]):
        return window
    run_open("-b", window["bundle"])
    for _ in range(20):
        time.sleep(0.1)
        now = next((w for w in windows() if not blocked(w["bundle"])), None)
        if now and now["pid"] == window["pid"]:
            time.sleep(0.2)                          # let the window finish drawing
            return now
    raise UIError(f"Could not bring {window['app']} forward.")


# ---------------------------------------------------------------- accessibility tree

def _value(v):
    """AXValue -> tuple of floats, for points and sizes."""
    for kind, fields in ((AS.kAXValueCGPointType, ("x", "y")), (AS.kAXValueCGSizeType, ("width", "height"))):
        ok, out = AS.AXValueGetValue(v, kind, None)
        if ok:
            return tuple(float(getattr(out, f)) for f in fields)
    return None


def _read(element):
    err, values = AS.AXUIElementCopyMultipleAttributeValues(element, ATTRS, 0, None)
    if err or values is None:
        return None
    out = {}
    for name, v in zip(ATTRS, values):
        if name in ("AXPosition", "AXSize"):
            try:
                out[name] = _value(v)
            except (TypeError, ValueError):
                out[name] = None
        elif name == "AXChildren":
            out[name] = list(v) if hasattr(v, "count") and not isinstance(v, str) else []
        else:
            out[name] = v if isinstance(v, (str, bool, int, float)) else None
    return out


def _node(element, a, origin, children):
    secure = "Secure" in (a["AXSubrole"] or "") or a["AXRole"] == "AXSecureTextField"
    pos, size = a["AXPosition"], a["AXSize"]
    node = {"id": None, "name": a["AXTitle"] or "", "role": a["AXRole"], "description": a["AXDescription"],
            "role_description": a["AXRoleDescription"], "value": None if secure else a["AXValue"],
            "enabled": a["AXEnabled"] is not False, "secure": secure, "bbox": "", "visible_bbox": "",
            "children": children, "ax": element}
    if pos and size:
        node["position"] = f"{pos[0] - origin[0]};{pos[1] - origin[1]}"
        node["size"] = f"{size[0]};{size[1]}"
    return node


def _embeds_chromium(pid):
    """True for apps such as Spotify and Slack, whose window is a web page drawn by a built-in Chromium."""
    app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    if not app or not app.bundleURL():
        return False
    folder = Path(str(app.bundleURL().path())) / "Contents" / "Frameworks"
    return any((folder / f"{name}.framework").exists() for name in ("Chromium Embedded Framework", "Electron Framework"))


_asked = set()                                       # process ids already asked


def _ask_for_controls(pid):
    """These apps describe their controls only when an assistive program asks. True the first time for each app.

    The app keeps doing it until it quits. AXManualAccessibility is Electron's own switch; the others know
    AXEnhancedUserInterface, which VoiceOver uses.
    """
    if pid in _asked or not _embeds_chromium(pid):
        return False
    _asked.add(pid)
    app = AS.AXUIElementCreateApplication(pid)
    if AS.AXUIElementSetAttributeValue(app, "AXManualAccessibility", True):
        AS.AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface", True)
    return True


def _size(tree):
    return 1 + sum(_size(c) for c in tree["children"])


def read_tree(window, wait=3.0):
    """Accessibility tree of the window. The first time, it waits for a Chromium app to describe its controls."""
    asked = _ask_for_controls(window["pid"])
    tree = _read_tree(window)
    if not asked:
        return tree
    first = last = _size(tree)
    end = time.time() + wait
    while time.time() < end:
        time.sleep(0.4)
        tree = _read_tree(window)
        size = _size(tree)
        if size == last and size > first:            # it grew, and now it is complete
            break
        last = size
    return tree


def _read_tree(window, max_nodes=4000, seconds=8.0):
    """One reading, in the node format that data_prep.py understands."""
    app = AS.AXUIElementCreateApplication(window["pid"])
    AS.AXUIElementSetMessagingTimeout(app, 1.0)
    err, found = AS.AXUIElementCopyAttributeValue(app, "AXWindows", None)
    root = None
    for w in found or []:
        a = _read(w)
        if a and a["AXPosition"] and a["AXSize"]:
            (x, y), (ww, h) = a["AXPosition"], a["AXSize"]
            if max(abs(p - q) for p, q in zip((x, y, x + ww, y + h), window["box"])) < 3:
                root = w, a
                break
    if root is None:
        raise UIError(f"{window['app']} does not expose this window to Accessibility.")
    origin, start, count = root[1]["AXPosition"], time.time(), 0

    def visit(element, a):
        nonlocal count
        count += 1
        kids = []
        for c in a["AXChildren"]:
            if count >= max_nodes or time.time() - start > seconds:
                break
            ca = _read(c)
            if ca and ca["AXRole"]:
                kids.append(visit(c, ca))
        return _node(element, a, origin, kids)

    tree = visit(*root)
    tree["truncated"] = count >= max_nodes or time.time() - start > seconds
    return tree


def capture(window):
    """Screenshot of one window, without its shadow. The file is deleted right away."""
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        r = subprocess.run(["screencapture", "-x", "-o", "-l", str(window["id"]), path], capture_output=True, text=True)
        if r.returncode or not os.path.getsize(path):
            raise UIError(f"Screenshot failed. {r.stderr.strip()}")
        with Image.open(path) as img:
            return img.convert("RGB")
    finally:
        os.unlink(path)


# ---------------------------------------------------------------- highlight and click

class Highlight:
    """Red frame around a box in screen points. Clicks pass through it."""

    def __init__(self, box):
        self.args = [sys.executable, str(Path(__file__).resolve()), "highlight", *map(str, box)]

    def __enter__(self):
        self.p = subprocess.Popen(self.args, stdin=subprocess.PIPE)
        return self

    def __exit__(self, *_):
        self.p.terminate()
        self.p.wait()
        time.sleep(0.1)


def _highlight(x0, y0, x1, y1):
    import threading
    from AppKit import (NSApplication, NSBackingStoreBuffered, NSColor, NSMakeRect, NSScreen, NSStatusWindowLevel,
                        NSWindow)
    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(1)                      # no Dock icon
    top = NSScreen.screens()[0].frame().size.height  # AppKit counts from the bottom of the main screen
    pad = 4
    rect = NSMakeRect(x0 - pad, top - y1 - pad, x1 - x0 + 2 * pad, y1 - y0 + 2 * pad)
    w = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(rect, 0, NSBackingStoreBuffered, False)
    w.setOpaque_(False)
    w.setBackgroundColor_(NSColor.clearColor())
    w.setIgnoresMouseEvents_(True)
    w.setLevel_(NSStatusWindowLevel)
    w.contentView().setWantsLayer_(True)
    layer = w.contentView().layer()
    layer.setBorderWidth_(3)
    layer.setBorderColor_(NSColor.systemRedColor().CGColor())
    w.orderFrontRegardless()

    def quit_with_parent():
        sys.stdin.read()                             # returns when the parent process ends
        os._exit(0)
    threading.Thread(target=quit_with_parent, daemon=True).start()
    app.run()


def _same(node, box, a):
    if not a or a["AXRole"] != node["role"] or a["AXEnabled"] is False or not (a["AXPosition"] and a["AXSize"]):
        return False
    if (a["AXTitle"] or "") != node["name"] or a["AXDescription"] != node["description"]:
        return False
    if a["AXRole"] == "AXStaticText" and a["AXValue"] != node["value"]:
        return False                                 # a list that scrolled can show another title there
    (x, y), (w, h) = a["AXPosition"], a["AXSize"]
    return max(abs(p - q) for p, q in zip((x, y, x + w, y + h), box)) < 3


def click(window, node, full_box, visible_box, twice=False):
    """Click one element, after checking that it has not moved or changed. Boxes in screen points.

    `twice` is a double click with the mouse, which plays a song in a list.
    """
    if blocked(window["bundle"]):
        raise UIError("This app is on the never-act list, or macOS cannot identify it.")
    if not any(w["id"] == window["id"] and w["pid"] == window["pid"] for w in windows()):
        raise UIError("The window is gone. Nothing was clicked.")
    if not _same(node, full_box, _read(node["ax"])):
        raise UIError("The element moved or changed after you were asked. Nothing was clicked.")
    err, actions = AS.AXUIElementCopyActionNames(node["ax"], None)
    if not twice and not err and "AXPress" in (actions or []):
        err = AS.AXUIElementPerformAction(node["ax"], "AXPress")
        if err in (-25202, -25204, -25205):          # the press changed the window, and the element is gone
            return "pressed (the app gave no answer: check that it worked)"
        if err:
            # Do not retry with the mouse: some apps act and still report an error.
            raise UIError(f"The app reported error {err}. The click may or may not have worked: check the window.")
        return "pressed"
    NSRunningApplication.runningApplicationWithProcessIdentifier_(window["pid"]).activateWithOptions_(2)
    time.sleep(0.4)
    front = NSWorkspace.sharedWorkspace().frontmostApplication()
    point = ((visible_box[0] + visible_box[2]) / 2, (visible_box[1] + visible_box[3]) / 2)
    err, hit = AS.AXUIElementCopyElementAtPosition(AS.AXUIElementCreateSystemWide(), *point, None)
    hit_pid = AS.AXUIElementGetPid(hit, None)[1] if not err and hit else None
    if front.processIdentifier() != window["pid"] or hit_pid != window["pid"] or \
            not _same(node, full_box, _read(node["ax"])):
        raise UIError("Something is covering the element. Nothing was clicked.")
    for count in (1, 2) if twice else (1,):
        for kind in (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp):
            e = Quartz.CGEventCreateMouseEvent(None, kind, point, Quartz.kCGMouseButtonLeft)
            Quartz.CGEventSetIntegerValueField(e, Quartz.kCGMouseEventClickState, count)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, e)
            time.sleep(0.05)
    return "double-clicked" if twice else "clicked"


if __name__ == "__main__" and sys.argv[1:2] == ["highlight"]:
    _highlight(*map(float, sys.argv[2:6]))
