import pytest

pytest.importorskip("ApplicationServices")
import actions
import hands_free as hf

APPS = {"safari": ("Safari", "com.apple.Safari", "/S.app"), "terminal": ("Terminale", "com.apple.Terminal", "/T.app")}


@pytest.mark.parametrize("said,pages", [
    ("Scroll down", -0.8), ("Scroll down on the page", -0.8), ("scroll up a bit.", 0.3), ("scroll to the top", 40),
    ("scroll to the bottom of the page", -40), ("go back", None), ("click down", None)])
def test_scroll(said, pages):
    assert actions.scroll_pages(hf.command(said)) == pages


def test_close_app():
    assert actions.app_to_close(hf.command("Close Safari"), APPS)[0] == "Safari"
    for other in ("close the window", "close tab", "open Safari", "close Safari window"):
        assert actions.app_to_close(other, APPS) is None
    with pytest.raises(actions.UIError):
        actions.close_app(APPS["terminal"])


def test_folders():
    assert actions.folder("open the Downloads folder")[1].endswith("/Downloads")
    assert actions.folder("click Downloads", True) and actions.folder("click Downloads") is None
    assert actions.folder("open Safari") is None and actions.folder("open my cat pictures") is None
