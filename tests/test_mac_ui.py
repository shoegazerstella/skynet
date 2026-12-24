import pytest

pytest.importorskip("ApplicationServices")
import mac_ui as ui


def tree(n):
    return {"children": [{"children": []} for _ in range(n)]}


@pytest.fixture
def app(monkeypatch):
    """A fake app: `sizes` are the elements it shows at each reading, `calls` the switches that were set."""
    state = type("App", (), {"sizes": [3], "calls": [], "error": 0, "chromium": True})()
    state.calls = []

    def set_value(_, name, value):
        state.calls.append(name)
        return state.error
    monkeypatch.setattr(ui, "_asked", set())
    monkeypatch.setattr(ui, "_embeds_chromium", lambda pid: state.chromium)
    monkeypatch.setattr(ui.AS, "AXUIElementSetAttributeValue", set_value)
    monkeypatch.setattr(ui.time, "sleep", lambda s: None)
    monkeypatch.setattr(ui, "_read_tree", lambda w: tree(state.sizes.pop(0) if len(state.sizes) > 1 else state.sizes[0]))
    return state


def test_waits_until_the_controls_are_all_there(app):
    app.sizes = [3, 3, 20, 50, 50, 99]
    assert len(ui.read_tree({"pid": 1})["children"]) == 50
    assert app.calls == ["AXManualAccessibility"]
    ui.read_tree({"pid": 1})
    assert len(app.calls) == 1                       # asked only once


def test_second_switch_when_the_first_is_unknown(app):
    app.error, app.sizes = -25205, [3, 9, 9]
    ui.read_tree({"pid": 1})
    assert app.calls == ["AXManualAccessibility", "AXEnhancedUserInterface"]


def test_gives_up_when_the_app_does_not_answer(app):
    assert len(ui.read_tree({"pid": 1}, wait=0.01)["children"]) == 3


def test_other_apps_are_not_touched(app):
    app.chromium = False
    ui.read_tree({"pid": 1})
    assert app.calls == []
