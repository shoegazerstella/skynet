from PIL import Image

import assist
import mac_ui
from test_data_prep import node


def window_with(n, cols=10):
    kids = [node(None, f"B{i}", 20 + 95 * (i % cols), 60 + 60 * (i // cols), 50, 20, bbox=False) for i in range(n)]
    return node(None, "Win", 0, 0, 1000, 700, "AXWindow", kids, bbox=False)


def run(tree, wanted, seen=None):
    """Fake model that reads the tag next to the wanted element through the drawing call."""
    box, items, texts = assist.find_candidates(tree)
    img, real, current = Image.new("RGB", (1000, 700), "white"), assist.dp.draw_tags, {}

    def spy(im, tagged, *rest):
        out = real(im, tagged, *rest)
        current.clear()
        current.update({tuple(b): l for l, b in tagged})
        return out

    def score(_, letters):
        assert len(letters) <= 24
        if seen is not None:
            seen.append(len(letters))
        target = next((tuple(i["box"]) for i in items if i["node"]["name"] == wanted), None)
        best = current.get(target, "0")
        return {o: 0.9 if o == best else 0.01 for o in [*letters, "0"]}
    assist.dp.draw_tags = spy
    try:
        return assist.choose(img, box, items, texts, score)
    finally:
        assist.dp.draw_tags = real


def test_finds_target_in_one_or_many_rounds():
    for n in (1, 5, 24, 60):
        seen = []
        choice, conf, _ = run(window_with(n), f"B{n - 1}", seen)
        assert choice["node"]["name"] == f"B{n - 1}" and conf == 0.9
        assert sum(seen) >= n


def test_none_when_nothing_fits():
    assert run(window_with(60), "missing")[0] is None


def test_every_group_guessing_still_ends():
    tree = window_with(100)
    box, items, texts = assist.find_candidates(tree)
    choice, _, log = assist.choose(Image.new("RGB", (1000, 700), "white"), box, items, texts,
                                   lambda _, l: {**{x: 0.01 for x in l}, "0": 0.0, l[0]: 0.9})
    assert choice is not None and log["rounds"] < 20


def test_disabled_and_password_fields_are_not_candidates():
    tree = window_with(3)
    tree["children"][0]["enabled"] = False
    tree["children"][1]["secure"] = True
    assert [i["node"]["name"] for i in assist.find_candidates(tree)[1]] == ["B2"]


def test_confirmation_is_explicit():
    for reply in ("", "n", "maybe", "si"):
        assert not assist.confirm(False, lambda _: reply)
    assert assist.confirm(False, lambda _: "Y")
    assert not assist.confirm(True, lambda _: "y") and assist.confirm(True, lambda _: "yes")
    assert assist.is_risky("Clean up", {"name": "Move to Trash"}) and assist.is_risky("invia la mail", {"name": "OK"})
    assert not assist.is_risky("Open settings", {"name": "Settings"})
    assert assist.is_risky("click it", {"value": "Delete"}) and assist.is_risky("click it", {"role_description": "button"})


def test_blocked_apps():
    for b in ("com.apple.Terminal", "com.1password.1password", "com.apple.systempreferences"):
        assert mac_ui.blocked(b)
    assert mac_ui.blocked(None) and not mac_ui.blocked("com.apple.Safari")


def test_click_refuses_when_element_changed(monkeypatch):
    acted = []
    win = {"id": 1, "pid": 2, "app": "X", "bundle": "a.b", "box": (0, 0, 100, 100)}
    n = {"role": "AXButton", "name": "OK", "description": None, "ax": object()}
    state = {"AXRole": "AXButton", "AXTitle": "OK", "AXDescription": None, "AXEnabled": True,
             "AXPosition": (10, 10), "AXSize": (20, 20)}
    monkeypatch.setattr(mac_ui, "windows", lambda: [win])
    monkeypatch.setattr(mac_ui, "_read", lambda _: state)
    monkeypatch.setattr(mac_ui.AS, "AXUIElementCopyActionNames", lambda *_: (0, ["AXPress"]))
    monkeypatch.setattr(mac_ui.AS, "AXUIElementPerformAction", lambda *_: acted.append(1) or 0)
    box = (10, 10, 30, 30)
    assert mac_ui.click(win, n, box, box) == "pressed" and acted == [1]
    for change in ({"AXTitle": "Delete"}, {"AXPosition": (50, 10)}, {"AXEnabled": False}):
        old = dict(state)
        state.update(change)
        try:
            mac_ui.click(win, n, box, box)
            raise AssertionError("should have refused")
        except mac_ui.UIError:
            pass
        state.clear()
        state.update(old)
    assert acted == [1]
