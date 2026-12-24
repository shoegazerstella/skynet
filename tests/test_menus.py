from pathlib import Path

import pytest

pytest.importorskip("ApplicationServices")
import assist
import hands_free as hf
import menus

FINDER = "/System/Library/CoreServices/Finder.app"


def item(path, char=None, mods=None, enabled=True):
    return {"path": tuple(path.split(" > ")), "enabled": enabled, "char": char, "mods": mods}


ITALIAN = [item("Finder > Svuota il Cestino…"), item("File > Nuova finestra del Finder", "N", 0),
           item("File > Nuova cartella", "N", 1), item("File > Nuovo pannello", "T", 0),
           item("Composizione > Annulla", "Z", 0), item("Composizione > Copia", "C", 0, enabled=False),
           item("Finder > Nascondi Finder", "H", 0), item("Finestra > Contrai", "M", 0), item("Vista > come icone", "1", 0)]
CHROME = [item("File > Nuova scheda", "T", 0), item("Visualizza > Ricarica questa pagina", "R", 0),
          item("Visualizza > Aumenta lo zoom", "+", 0)]


@pytest.mark.parametrize("task,title", [
    ("New folder", "Nuova cartella"), ("create a new folder", "Nuova cartella"), ("open a new window",
     "Nuova finestra del Finder"), ("New tab.", "Nuovo pannello"), ("undo", "Annulla"),
    ("click the New Folder command", "Nuova cartella"), ("hide Finder", "Nascondi Finder"),
    ("minimize the window", "Contrai"), ("show as icons", "come icone"), ("show files as icons", "come icone"), ("empty the trash", "Svuota il Cestino…"), ("copy", None), ("new folder with my photos", None), ("find cats", None)])
@pytest.mark.skipif(not Path(FINDER).exists(), reason="needs a Mac")
def test_english_words_find_italian_items(task, title):
    tables = [menus.translations(FINDER, "it"), menus.translations(menus.APPKIT, "it")]
    found = menus.match(task, ITALIAN, tables, ["Finder"], "com.apple.finder")
    assert (found and found["path"][-1]) == title


def test_shortcuts_when_there_are_no_translations():
    get = lambda task, bundle: menus.match(task, CHROME, bundle=bundle)
    assert get("open a new tab", "com.google.Chrome")["path"][-1] == "Nuova scheda"
    assert get("refresh the page", "com.google.Chrome")["path"][-1] == "Ricarica questa pagina"
    assert get("zoom in", "com.example")["path"][-1] == "Aumenta lo zoom"
    assert get("open a new tab", "com.example") is None      # Command-T means other things elsewhere


def test_two_items_with_the_same_name_are_not_guessed():
    items = [item("View > Sort By > Name"), item("View > Clean Up By > Name")]
    assert menus.match("select name", items) is None
    assert menus.match("sort by name", items)["path"] == ("View", "Sort By", "Name")


def test_risky_items_ask_first_also_in_italian():
    trash = {**ITALIAN[0], "english": "empty trash"}
    assert assist.menu_risky("empty the trash", trash)
    assert assist.menu_risky("do it", {**item("File > Elimina"), "english": "x"})
    assert not assist.menu_risky("new folder", {**ITALIAN[2], "english": "new folder"})


def test_which_words_reach_the_menus():
    assert hf.command("Save.") and hf.command("undo") and hf.command("minimize the window")
    assert hf.command("close") is None and hf.command("nice") is None
    assert hf.menu_only("Save.") and hf.menu_only("move to trash") and not hf.menu_only("click save")
    assert assist.on_screen("click Downloads") and not assist.on_screen("click Downloads in the menu")
    assert not assist.on_screen("new folder")


def test_spoken_tasks_choose_between_menu_and_window(monkeypatch):
    import types
    import mac_ui
    window = {"app": "Finder", "bundle": "com.apple.finder", "pid": 1, "id": 1, "box": (0, 0, 9, 9)}
    monkeypatch.setattr(mac_ui, "pick_window", lambda app=None: window)
    monkeypatch.setattr(mac_ui, "bring_forward", lambda w: w)
    monkeypatch.setattr(mac_ui, "windows", lambda: [window])
    monkeypatch.setattr(mac_ui, "Highlight", lambda box: None)
    monkeypatch.setattr(menus, "find", lambda task, w: None if "nothing" in task else {
        **ITALIAN[2], "english": "new folder"})
    asked = []

    def decide(task, a, dm, forward=False, near=None):
        asked.append(task)
        return {"window": window, "node": {"name": "Seen", "role": "AXButton"}, "full": (), "visible": (),
                "confidence": 0.95 if "sure" in task else 0.4 if "it" in task else 0.75}
    monkeypatch.setattr(assist, "decide", decide)
    get = lambda task: assist.prepare(task, types.SimpleNamespace(app=None), None)
    assert "Nuova cartella" in get("new folder")["text"] and asked == []
    assert "question" in get("minimize nothing") and asked == []     # never a guess
    assert "Seen" in get("click sure")["text"]
    assert "Nuova cartella" in get("click it")["text"]           # unsure on screen, exact in the menu
    assert "Seen" in get("search nothing")["text"]
    monkeypatch.setattr(menus, "find", lambda task, w: None)
    assert "act" not in get("click it")                          # below 50% nothing is clicked, it asks
    assert get("click sure")["sure"]


@pytest.mark.parametrize("confidence,same_name,result", [
    (0.75, False, "acts"), (0.68, False, "asks"), (0.45, False, "question"), (0.45, True, "asks")])
def test_an_unsure_choice_asks_first(monkeypatch, confidence, same_name, result):
    import types
    import mac_ui
    window = {"app": "Safari", "bundle": "com.apple.Safari", "pid": 1, "id": 1, "box": (0, 0, 9, 9)}
    monkeypatch.setattr(mac_ui, "pick_window", lambda app=None: window)
    monkeypatch.setattr(mac_ui, "bring_forward", lambda w: w)
    monkeypatch.setattr(mac_ui, "windows", lambda: [window])
    monkeypatch.setattr(mac_ui, "Highlight", lambda box: None)
    monkeypatch.setattr(menus, "find", lambda task, w: None)
    monkeypatch.setattr(assist, "decide", lambda *a, **k: {
        "window": window, "node": {"name": "Google", "role": "AXButton"}, "full": (), "visible": (),
        "confidence": confidence, "same_name": same_name})
    action = assist.prepare("click on Google", types.SimpleNamespace(app=None), None)
    assert ("question" if "question" in action else "acts" if action["sure"] else "asks") == result


@pytest.mark.skipif(not Path(FINDER).exists(), reason="needs a Mac")
def test_window_elements_by_name():
    tables = [menus.translations(FINDER, "it"), menus.translations(menus.FOLDERS, "it")]
    nodes = [{"name": n} for n in ("Download", "Scrivania", "Documenti", "Indietro", "Report 2024", "Scrivania")]
    get = lambda task: [n["name"] for n in menus.named(task, nodes, tables, ["Finder"])]
    assert get("click Downloads") == ["Download"] and get("open the Documents folder") == ["Documenti"]
    assert get("click the back button") == ["Indietro"] and get("click report 2024") == ["Report 2024"]
    assert get("click Desktop") == ["Scrivania", "Scrivania"] and get("click the big thing") == []


def test_disabled_commands_are_explained(monkeypatch):
    window = {"app": "Safari", "bundle": "com.apple.Safari", "pid": 1}
    monkeypatch.setattr(menus, "read", lambda pid: [item("Cronologia > Indietro", "ò", 0, enabled=False)])
    monkeypatch.setattr(menus, "app_texts", lambda w: ([menus.translations(menus.FINDER, "it")], ["Safari"]))
    found = menus.find("Go back", window)
    assert found and menus.usable(found, window, False) is None
    with pytest.raises(menus.UIError, match="not available"):
        menus.usable(found, window, True)


@pytest.mark.parametrize("said,button", [
    ("Remove this file", "OK"), ("Can you remove the bookmark?", "OK"), ("click the first button", "Remove from Favorites…"),
    ("click the first button", "Rimuovi")])
def test_remove_always_asks(said, button):
    assert assist.is_risky(hf.command(said), {"name": button})
    assert assist.menu_risky(hf.command(said), {"path": ("Edit", button), "english": button.lower()})


@pytest.mark.parametrize("said,key", [("Click seven", "7"), ("Press the number six.", "6"), ("click 7", "7"), ("click zero", "0")])
def test_spoken_digits_match_calculator_keys(said, key):
    nodes = [{"name": str(n)} for n in range(10)] + [{"name": "Seventy"}]
    assert [n["name"] for n in menus.named(said, nodes)] == [key]
