import io
import json

import numpy as np
import pytest
from PIL import Image

import data_extra as dx
import data_prep as dp
from test_data_prep import node


def png(seed):
    """A blocky random image, different for each seed."""
    blocks = np.random.default_rng(seed).integers(120, 255, (7, 10), dtype=np.uint8)
    f = io.BytesIO()
    Image.fromarray(blocks).resize((1000, 700), Image.NEAREST).save(f, "PNG")
    return {"bytes": f.getvalue()}


def source(seed, title, box=None):
    kids = [node(None, f"Action {i}", 100 + 200 * (i % 4), 100 + 150 * (i // 4), 100, 40, bbox=False) for i in range(12)]
    tree = {"image": png(seed), "accessibility": json.dumps(node(None, title, 0, 0, 1000, 700, "AXWindow", kids, bbox=False))}
    tasks = []
    for i in range(12):
        x, y, w, h = (100 + 200 * (i % 4), 100 + 150 * (i // 4), 100, 40) if box is None else box
        # The box covers only the text inside the control.
        tasks.append({"image": tree["image"], "x1": x + 15, "y1": y + 8, "x2": x + w - 15, "y2": y + h - 8,
                      "image_width": 1000, "image_height": 700, "command": f"do action {i}", "visual_description": ""})
    return tree, tasks


def held(tmp_path, app, seed=99):
    path = tmp_path / "held.png"
    path.write_bytes(png(seed)["bytes"])
    return [{"app_name": app, "path": str(path)}]


def build(tmp_path, sources, held_out, **kw):
    trees, tasks = [s[0] for s in sources], [t for s in sources for t in s[1]]
    return dx.build_extra(tmp_path / "out", held_out, tasks=tasks, trees=trees, max_side=1000, log=lambda *_: None, **kw)


def test_builds_right_answers_and_respects_limits(tmp_path):
    recs = build(tmp_path, [source(1, "Alpha"), source(2, "Beta")], held(tmp_path, "com.x.other"), n=10, per_screen=4)
    assert len(recs) == 8
    for r in recs:
        i = int(r["task"].split()[-1])
        x, y = 100 + 200 * (i % 4), 100 + 150 * (i // 4)
        assert r["target_box"] == [x, y, x + 100, y + 40]
        if r["answer"] != "0":
            assert r["boxes"][r["answer"]] == r["target_box"]
    assert [r["file_name"] for r in dp.load_split(tmp_path / "out", "train")] == [r["file_name"] for r in recs]


def test_held_out_apps_and_screens_are_left_out(tmp_path):
    sources = [source(1, "Anki Note"), source(2, "Beta")]
    recs = build(tmp_path, sources, held(tmp_path, "net.ankiweb.dtop"), n=8, per_screen=8)
    assert {r["app_name"] for r in recs} == {"Screen2AX: beta"}
    recs = build(tmp_path, sources, held(tmp_path, "com.x.other", seed=2), n=8, per_screen=8)
    assert {r["app_name"] for r in recs} == {"Screen2AX: anki note"}


def test_tree_of_another_window_state_is_rejected(tmp_path):
    recs = build(tmp_path, [source(1, "Alpha", box=(700, 600, 80, 30))], held(tmp_path, "com.x.other"), n=5)
    assert recs == []


@pytest.mark.parametrize("title,app,hit", [
    ("Anki_Note", "net.ankiweb.dtop", True), ("Microsoft Word", "com.microsoft.Word", True),
    ("Preferences", "com.morganwang.AppIconGenerator", False), ("Untitled", "com.hisa.LinNote", False)])
def test_app_names(title, app, hit):
    assert bool(dx.mentions(title, " ", [app])) == hit
