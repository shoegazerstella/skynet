import pytest

import mac_ui
import visible_text as vt
from test_data_prep import node

SONGS = [("We Wish You a Merry Christmas", "The Corner Booth Trio"), ("Frosty the Snowman", "Seiden Trio"),
         ("Silent Night", "Thames Quartet"), ("The Christmas Song", "Olivia Dean"), ("Silent Night", "Emergence Quartet")]


def text(value, x, y, w=150, h=18):
    return {**node(None, "", x, y, w, h, "AXStaticText", bbox=False), "value": value}


def playlist():
    """Like the Spotify window: number, title as text, artist as link, and the player below with a title of the list."""
    kids = [text("Cozy Christmas Jazz", 250, 40, 300, 40)]
    for n, (title, artist) in enumerate(SONGS):
        y = 200 + 56 * n
        kids += [text(str(n + 1), 125, y + 10, 10), text(title, 205, y),
                 node(None, artist, 205, y + 21, 90, 18, "AXLink", [text(artist, 205, y + 21, 90)], bbox=False),
                 node(None, "Aggiungi a Brani che ti piacciono", 490, y + 5, 20, 20, bbox=False), text("2:16", 540, y + 10, 30)]
    kids.append(text("Frosty the Snowman", 85, 650))
    return node(None, "Spotify", 0, 0, 1000, 700, "AXWindow", kids, bbox=False)


@pytest.mark.parametrize("task,row", [
    ("Play Frosty the Snowman", 2), ("play the Christmas song by Olivia Dean", 4), ("play the fourth song in this list?", 4),
    ("play the fourth song, the Christmas song by Olivia Dean", 4), ("play track 3", 3), ("play the 1st song", 1),
    ("play Silent Night by Emergence Quartet", 5), ("play Silent Night", None), ("play the ninth song", None),
    ("play the music", None), ("play Frosty the Snowman by Olivia Dean", None)])
def test_play_a_song_of_the_list(task, row):
    found = vt.find(task, playlist(), "com.spotify.client")
    assert (found and (found[0]["box"][1], found[1])) == (row and (200 + 56 * (row - 1), True))


def test_other_tasks_and_apps():
    get = lambda task, app="a.b": vt.find(task, playlist(), app)
    assert get("press, We Wish You a Merry Christmas")[1] is False      # one click
    assert get("click Frosty the Snowman") is None                      # twice on screen: do not guess
    assert get("click Seiden Trio") is None                             # a link: found as a control
    assert get("play The Christmas Song") is None                       # not a music player


def test_double_click_and_changed_text(monkeypatch):
    sent = []
    win = {"id": 1, "pid": 2, "app": "X", "bundle": "a.b", "box": (0, 0, 100, 100)}
    n = {"role": "AXStaticText", "name": "", "description": None, "value": "Frosty", "ax": object()}
    state = {"AXRole": "AXStaticText", "AXTitle": "", "AXDescription": None, "AXEnabled": None, "AXValue": "Frosty",
             "AXPosition": (10, 10), "AXSize": (20, 20)}

    class App:
        def activateWithOptions_(self, _): pass
        def processIdentifier(self): return 2
        def frontmostApplication(self): return self
        def runningApplicationWithProcessIdentifier_(self, _): return self
        def sharedWorkspace(self): return self
    monkeypatch.setattr(mac_ui, "NSRunningApplication", App())
    monkeypatch.setattr(mac_ui, "NSWorkspace", App())
    monkeypatch.setattr(mac_ui.time, "sleep", lambda s: None)
    monkeypatch.setattr(mac_ui, "windows", lambda: [win])
    monkeypatch.setattr(mac_ui, "_read", lambda _: state)
    monkeypatch.setattr(mac_ui.AS, "AXUIElementCopyActionNames", lambda *_: (0, ["AXPress"]))
    monkeypatch.setattr(mac_ui.AS, "AXUIElementCopyElementAtPosition", lambda *_: (0, object()))
    monkeypatch.setattr(mac_ui.AS, "AXUIElementGetPid", lambda *_: (0, 2))
    field = mac_ui.Quartz.kCGMouseEventClickState
    monkeypatch.setattr(mac_ui.Quartz, "CGEventPost",
                        lambda _, e: sent.append(mac_ui.Quartz.CGEventGetIntegerValueField(e, field)))
    box = (10, 10, 30, 30)
    assert mac_ui.click(win, n, box, box, twice=True) == "double-clicked" and sent == [1, 1, 2, 2]
    state["AXValue"] = "Silent Night"
    with pytest.raises(mac_ui.UIError):
        mac_ui.click(win, n, box, box, twice=True)
    assert len(sent) == 4
