import pytest

pytest.importorskip("ApplicationServices")
import assist
import open_app as oa

APPS = {"safari": ("Safari", "com.apple.Safari", "/S.app"), "notes": ("Note", "com.apple.Notes", "/N.app"),
        "google chrome": ("Google Chrome", "com.google.Chrome", "/C.app"),
        "terminal": ("Terminale", "com.apple.Terminal", "/T.app")}


@pytest.mark.parametrize("task,shown", [
    ("Hey, open Safari", "Safari"), ("open safari.", "Safari"), ("Please launch the Notes app", "Note"),
    ("Can you open Chrome, please?", "Google Chrome"),
    ("open the Downloads folder", None), ("open Safari settings", None), ("click Safari", None),
    ("open", None), ("reopen Safari", None), ("do not open Safari", None)])
def test_find_app(task, shown):
    app = oa.find_app(task, APPS)
    assert (app and app[0]) == shown


def test_opens_only_after_yes(capsys):
    opened = []
    for answer in ("", "n", "yep"):
        assist.run_open(APPS["safari"], False, lambda _: answer, opened.append)
    assist.run_open(APPS["safari"], True, lambda _: "y", opened.append)
    assist.run_open(APPS["terminal"], False, lambda _: "y", opened.append)
    assert opened == []
    assist.run_open(APPS["safari"], False, lambda _: "y", opened.append)
    assert opened == [APPS["safari"]]
    with pytest.raises(oa.UIError):
        oa.open_app(APPS["terminal"])
