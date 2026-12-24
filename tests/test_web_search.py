import pytest

pytest.importorskip("ApplicationServices")
import hands_free as hf
import web_search as ws

APPS = {"safari": ("Safari", "com.apple.Safari", "/S.app"), "notes": ("Note", "com.apple.Notes", "/N.app"),
        "google chrome": ("Google Chrome", "com.google.Chrome", "/C.app")}


def parse(said, front="com.apple.finder"):
    task = hf.command(said)
    if not task:
        return "ignored"
    app, rest = ws.split_app(task, APPS)
    found = rest and ws.find(rest, app, front, APPS)
    return found and (found[0], found[1] and found[1][1])


@pytest.mark.parametrize("said,expected", [
    ("Now on Safari search the weather in Milan", ("the weather in Milan", "com.apple.Safari")),
    ("On Safari, search for the weather in Milan.", ("the weather in Milan", "com.apple.Safari")),
    ("Search the weather in Milan on Chrome", ("the weather in Milan", "com.google.Chrome")),
    ("Google the weather in Milan", ("the weather in Milan", None)),
    ("Search the web for cats", ("cats", None)), ("search cats on Google", ("cats", None)),
    ("search cats", None),
    ("in Notes search for cats", None), ("on Banana search cats", None),
    ("on the other hand it is fine", "ignored"), ("in Milan it rains", "ignored")])
def test_phrases(said, expected):
    assert parse(said) == expected


def test_browser_in_front_is_enough():
    assert parse("search cats", "com.google.Chrome") == ("cats", "com.google.Chrome")
    assert parse("search field", "com.google.Chrome") is None


def test_other_commands_inside_an_app():
    app, rest = ws.split_app(hf.command("on Safari, new tab"), APPS)
    assert (app[0], rest) == ("Safari", "new tab")
    assert ws.split_app("new tab", APPS) == (None, "new tab")


def test_words_are_encoded(monkeypatch):
    calls = []
    monkeypatch.setattr(ws, "run_open", lambda *args: calls.append(args))
    ws.search("a&b c", APPS["safari"])
    assert calls == [("-b", "com.apple.Safari", ws.URL + "a%26b+c")]


@pytest.mark.parametrize("said", ["Search red fox on Wikipedia.", "search for red fox on Wikipedia", "Search Wikipedia for red fox",
                                  "Look up red fox in Wikipedia"])
def test_wikipedia(said, monkeypatch):
    opened = []
    monkeypatch.setattr(ws, "run_open", lambda *a: opened.append(a))
    found = ws.find(hf.command(said), None, "com.google.Chrome", APPS)
    assert found[0] == "red fox"
    ws.search(*found)
    assert opened == [("-b", "com.google.Chrome", "https://en.wikipedia.org/w/index.php?search=red+fox")]
    assert ws.find(hf.command(said), None, "com.apple.finder", APPS)[1] is None         # the default browser


SPOTIFY = ("Spotify", "com.spotify.client", "/Sp.app")


@pytest.mark.parametrize("said,front", [
    ("Search for Christmas playlist", "com.spotify.client"), ("search Christmas playlist on Spotify", "com.apple.finder"),
    ("On Spotify, search for Christmas playlist", "com.apple.finder"), ("Search Spotify for Christmas playlist.", "com.google.Chrome")])
def test_spotify(said, front, monkeypatch):
    apps, opened = {**APPS, "spotify": SPOTIFY}, []
    monkeypatch.setattr(ws, "run_open", lambda *a: opened.append(a))
    app, rest = ws.split_app(hf.command(said), apps)
    ws.search(*ws.find(rest, app, front, apps))
    assert opened == [("-b", "com.spotify.client", "spotify:search:Christmas%20playlist")]


def test_spotify_in_front_leaves_other_searches_alone():
    front = "com.spotify.client"
    assert parse("search the web for cats", front) == ("cats", None)
    assert parse("search cats on Safari", front) == ("cats", "com.apple.Safari")
    for said in ("search for", "search field"):
        assert parse(said, front) is None
    assert ws.find("search Spotify for jazz", None, "com.apple.finder", APPS) is None      # not installed
