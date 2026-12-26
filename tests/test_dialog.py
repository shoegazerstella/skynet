import pytest

import assist
import dialog
from test_assist import window_with
from test_hands_free import Rig, quick, quit_when  # noqa: F401  (quick is a fixture)


def item(name, **more):
    return {"node": {"name": name, "description": None, **more}}


def two(retry=True):
    return dialog.ask("Hm.", [("Downloads", "A"), ("Shared Documents", "B")], retry)


@pytest.mark.parametrize("said,meaning", [
    ("Two.", ("option", "B")), ("the first one", ("option", "A")), ("number 2", ("option", "B")),
    ("click the second one", ("option", "B")), ("Downloads", ("option", "A")), ("open documents", ("option", "B")),
    ("No, thanks.", ("no", None)), ("never mind", ("no", None)), ("Pictures", ("retry", "click Pictures")),
    ("yes", (None, None)), ("so then I told him all about it", (None, None)), ("", (None, None))])
def test_reply(said, meaning):
    assert dialog.reply(said, two()) == meaning


def test_reply_without_retry_and_yes_to_one_choice():
    assert dialog.reply("Pictures", two(retry=False)) == (None, None)
    assert dialog.reply("yes", dialog.ask("Hm.", [("Downloads", "A")])) == ("option", "A")


def test_a_name_wins_over_a_number():
    assert dialog.reply("2", dialog.ask("Hm.", [("2", "key"), ("Clear", "other")])) == ("option", "key")


def test_options_from_names_and_model():
    items = [item("Downloads"), item("Desktop"), item(""), item("Downloads"), item("", value="my secret note")]
    ranked = [(items[4], 0.5), (items[1], 0.2), (items[2], 0.2), (items[3], 0.01)]
    names = [n for n, _ in dialog.options("click the downlods", items, ranked)]
    assert names == ["Downloads", "Desktop"]                    # misheard, no duplicates, no private values


def test_choose_ranks_what_the_model_saw():
    from PIL import Image
    box, items, texts = assist.find_candidates(window_with(30))
    _, _, log = assist.choose(Image.new("RGB", (1000, 700), "white"), box, items, texts,
                              lambda _, l: {**{x: 0.01 for x in l}, l[0]: 0.3, "0": 0.6})
    p = [p for _, p in log["ranked"]]
    assert len(p) == 30 and p == sorted(p, reverse=True) and p[0] == 0.3


class Voice:
    def __init__(self): self.stopped = False
    def poll(self): return 0
    def terminate(self): self.stopped = True
    def wait(self): pass


def talking(answers, typed=False, options=("Downloads", "Documents"), **kw):
    """A rig that does not understand "click reports" and gets these answers."""
    import contextlib
    tasks, said, answers = [], [], list(answers)

    def act(name):
        return {"text": name, "sure": kw.get("sure", True), "frame": contextlib.nullcontext(),
                "act": lambda: rig.done.append(name) or "ok"}

    def prepare(task):
        tasks.append(task)
        return act(task) if task.startswith("open") else dialog.ask("What?", [(n, act(n)) for n in options])

    def on_show(r, state, text):
        if state == "question" and answers:
            a = answers.pop(0)
            r.put("keys", a) if typed else r.put("speech", "TEXT " + a)
        elif state in ("listening", "question", "confirm") and tasks and not answers:
            r.put("keys", "q")
    rig = Rig(prepare, on_show=on_show)
    make = rig.loop.microphone
    rig.mic_lines = []

    def microphone():
        mic = make()
        mic.write = rig.mic_lines.append
        return mic
    rig.loop.microphone = microphone
    rig.loop.say = lambda text: said.append(text) or Voice()
    rig.tasks, rig.said = tasks, said
    return rig.run("click reports")


@pytest.mark.parametrize("typed", [False, True])
def test_asks_aloud_and_does_what_is_answered(typed):
    rig = talking(["the second one"], typed)
    assert rig.done == ["Documents"] and rig.said == ["What? Did you mean 1 Downloads or 2 Documents?"]
    assert rig.mic_lines == ["MUTE", "LISTEN"]                  # it never hears itself


def test_no_and_a_new_command():
    assert talking(["no"]).done == []
    assert talking(["open Safari"]).done == ["open Safari"]


def test_another_name_is_tried_once():
    rig = talking(["Pictures", "Movies"])
    assert rig.tasks == ["click reports", "click Pictures"] and rig.done == []


def test_a_risky_choice_still_needs_the_button():
    rig = talking(["one"], sure=False)
    assert rig.done == [] and "confirm" in rig.states


def test_question_expires(monkeypatch):
    import hands_free as hf
    monkeypatch.setattr(hf, "REPLY_SECONDS", 0.05)
    rig = Rig(lambda task: dialog.ask("What?"), on_show=quit_when("listening"))
    assert rig.run("click reports").states[-2:] == ["question", "listening"]


def test_help_only_when_called_and_again():
    seen = []
    rig = Rig(on_show=lambda r, s, t: (seen.append(t), r.put("keys", "q")) if s == "question" else None)
    rig.run("nice weather today", "open Safari", "again", "Skynet, how are you?")
    assert rig.done == ["open Safari", "open Safari"] and seen == [dialog.HELP]


def test_from_a_window_to_a_click(monkeypatch):
    """The whole way, with a pretend window and model: the model finds nothing, and the answer clicks the right element."""
    import types
    from PIL import Image
    import mac_ui
    import menus
    tree = {**window_with(30), "truncated": False}
    tree["children"][7]["name"] = "Quarterly reports"
    tree["children"][9]["name"] = "Delete reports"
    window = {"app": "Files", "bundle": "a.b", "pid": 1, "id": 1, "box": (100, 50, 1100, 750)}
    clicked = []
    for name, fake in {"pick_window": lambda app=None: window, "bring_forward": lambda w: w, "windows": lambda: [window],
                       "read_tree": lambda w: tree, "capture": lambda w: Image.new("RGB", (1000, 700), "white"),
                       "click": lambda w, node, full, visible, twice: clicked.append((node["name"], full[:2])) or "pressed"}.items():
        monkeypatch.setattr(mac_ui, name, fake)
    monkeypatch.setattr(menus, "find", lambda task, w: None)
    monkeypatch.setattr(menus, "app_texts", lambda w: ([], ["Files"]))
    monkeypatch.setattr(assist, "make_score", lambda dm, task: lambda _, l, names: {**{x: 0.001 for x in l}, "0": 0.9})
    a = types.SimpleNamespace(app=None, max_side=1024, warn_below=0.7)
    q = assist.prepare("click the report", a, None)
    assert {n for n, _ in q["options"]} == {"Quarterly reports", "Delete reports"} and "in Files" in q["question"]
    kind, action = dialog.reply("quarterly", q)
    assert kind == "option" and action["sure"] and action["act"]() == "pressed"
    assert clicked == [("Quarterly reports", (785.0, 110.0))]
    assert not dialog.reply("delete reports", q)[1]["sure"]      # risky: Confirm is still needed


def test_one_clear_name_needs_no_model():
    titles = ["Cozy Christmas Jazz", "Christmas Jazz", "OLD CHRISTMAS JAZZY SONG", "Christmas Jazz, Blues & Soul", "Playlist"]
    get = lambda task, names: [i["node"]["name"] for i in dialog.clear(task, [item(n) for n in names])[0]]
    assert get("Click on old Christmas jazz songs is", titles) == ["OLD CHRISTMAS JAZZY SONG"]
    assert get("click Christmas", titles) == get("click the big thing", titles) == []       # not clear: ask or use the model
    songs = ["The Christmas Song", "Riproduci The Christmas Song di Olivia Dean", "Riproduci Santa Tell Me di Ariana Grande"]
    assert get("play the Christmas song by Olivia Dean", songs) == [songs[1]]
    assert get("play the Christmas song by Olivia Dean", songs[:1]) == []                   # a title does not play
    assert get("play the fourth song in this list", songs) == []


@pytest.mark.parametrize("said,task", [
    ("Reproduce the fourth song, the Christmas song by Olivia Dean", "play the fourth song, the Christmas song by Olivia Dean"),
    ("Can you reproduce the fourth song in this list?", "play the fourth song in this list?"),
    ("Listen to the first song", "play the first song"), ("Can you sing something", None)])
def test_other_words_for_the_same_command(said, task):
    import hands_free as hf
    assert hf.command(said) == task
    assert task or hf.CALLED.match(said) and not hf.CALLED.match("nice weather today")


@pytest.mark.parametrize("task,name", [
    ("click mute", "Unmute"), ("click unlike this song", "Like this song"), ("click like this song", "Unlike this song"),
    ("turn on the living room light", "Turn off living room light"), ("click install update", "Uninstall update"),
    ("click save the big document", "Don't save the big document"), ("click show the sidebar panel", "Hide the sidebar panel"),
    ("click connect the new speaker", "Disconnect the new speaker"), ("click lock the big screen", "Unlock the big screen")])
def test_the_opposite_is_never_alike(task, name):
    assert dialog.likeness(task, name) == 0 and dialog.clear(task, [item(name)]) == ([], 0.0)


def test_the_content_of_a_field_is_not_said():
    field = {"role": "AXTextField", "name": "", "description": None, "value": "my secret note"}
    assert dialog.aloud(field) == "this element" and dialog.aloud({**field, "name": "Title"}) == "Title"
    assert dialog.aloud({**field, "role": "AXStaticText", "value": "Frosty"}) == "Frosty"
    rig, said = Rig(), []
    rig.loop.tell = said.append
    rig.loop.ask("Click “my secret note”", "Click this element")
    assert said == ["Click this element? Press Confirm."]
