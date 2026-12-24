import json
import random

import pytest
from PIL import Image

import data_prep as dp


def node(i, name, x, y, w, h, role="AXButton", children=(), bbox=True, **kw):
    b = [x, y, x + w, y + h] if bbox else ""
    return {"id": i, "name": name, "role": role, "description": None, "value": None,
            "position": f"{x:.2f};{y:.2f}", "size": f"{w};{h}", "absolute_position": f"{x+100:.2f};{y+50:.2f}",
            "bbox": b, "visible_bbox": b, "children": list(children), **kw}


def make_row(children, target, action=None, dump=json.dumps, task="Save the file"):
    tree = node("w", "Win", 0, 0, 800, 600, "AXWindow", children)
    x, y, _, _ = dp.node_box(target)
    return {"app_name": "a.b", "task": task, "accessibility": json.dumps(tree), "element_data": dump(target),
            "action": action or f"left click ({x + 105}, {y + 55})"}


def grid(n=6):
    return [node(str(i), f"Item{i}", 60 + 180 * (i % 4), 60 + 90 * (i // 4), 80, 24) for i in range(n)]


def test_bbox_fallback_and_python_repr():
    kids = [dict(k, bbox="", visible_bbox="") for k in grid()]
    info = dp.analyze_row(make_row(kids, kids[2], dump=repr))
    assert info["target"]["box"] == (420, 60, 500, 84)
    assert len(info["others"]) == 5


def test_target_by_box_when_id_missing():
    kids = grid()
    t = {k: v for k, v in kids[1].items() if k != "id"}
    assert dp.analyze_row(make_row(kids, t))["target"]["node"]["name"] == "Item1"


def test_click_can_be_absolute_or_relative_but_must_hit():
    kids = grid()
    dp.analyze_row(make_row(kids, kids[0], "left click (70, 70)"))
    with pytest.raises(dp.Skip, match="click_outside"):
        dp.analyze_row(make_row(kids, kids[0], "left click (700, 500)"))


def test_other_actions_twins_and_hidden_are_skipped():
    kids = grid()
    with pytest.raises(dp.Skip, match="not_left_click"):
        dp.analyze_row(make_row(kids, kids[0], "type hello"))
    twin = node("t", "Item0", 60, 400, 80, 24)
    with pytest.raises(dp.Skip, match="twin"):
        dp.analyze_row(make_row(kids + [twin], kids[0]))
    hidden = dict(kids[0], visible_bbox="")
    with pytest.raises(dp.Skip, match="visible"):
        dp.analyze_row(make_row([hidden] + kids[1:], hidden))


def test_nested_duplicate_leaves_with_target():
    kids = grid()
    parent = node("p", "Wrapper", 58, 58, 84, 28, "AXLink", [kids[0]])
    info = dp.analyze_row(make_row([parent] + kids[1:], kids[0]))
    assert "p" not in {o["node"]["id"] for o in info["others"]}


def test_covered_by_sheet():
    kids = grid()
    sheet = node("s", "Sheet", 40, 40, 300, 200, "AXSheet")
    with pytest.raises(dp.Skip, match="covered"):
        dp.analyze_row(make_row(kids + [sheet], kids[0]))


def test_retina_scale_letters_and_limit():
    kids = [node(str(i), f"Item{i}", 30 + 95 * (i % 8), 40 + 60 * (i // 8), 50, 20) for i in range(40)]
    info = dp.analyze_row(make_row(kids, kids[0]))
    img = Image.new("RGB", (1600, 1200), "white")
    out, rec = dp.make_example(info, img, random.Random(1), max_side=1600)
    assert out.size == (1600, 1200) and len(rec["letters"]) == 24
    assert rec["boxes"][rec["answer"]] == [60, 80, 160, 120]
    out, rec = dp.make_example(info, img, random.Random(1), none_case=True, max_side=1024)
    assert max(out.size) == 1024 and rec["answer"] == "0" and len(rec["letters"]) == 24
    assert rec["target_box"] not in rec["boxes"].values()


def test_none_case_refused_when_similar_element_remains():
    kids = grid() + [node("z", "Item0 again", 60, 400, 80, 24)]
    info = dp.analyze_row(make_row(kids, kids[0]))
    assert not info["can_be_none"]
    with pytest.raises(dp.Skip):
        dp.make_example(info, Image.new("RGB", (800, 600)), random.Random(0), none_case=True)


def test_prompt_has_no_element_names():
    kids = grid()
    assert "Item" not in dp.prompt_for({"task": "Save the file"}) and "AX" not in dp.PROMPT
    assert dp.app_side("com.x.y") == dp.app_side("com.x.y")


def test_some_distractors_stay_untagged_so_zero_is_not_given_away():
    kids = grid(8)
    info = dp.analyze_row(make_row(kids, kids[0]))
    img = Image.new("RGB", (800, 600), "white")
    for seed in range(20):
        for none_case in (False, True):
            _, rec = dp.make_example(info, img, random.Random(seed), none_case)
            untagged = len(kids) - len(rec["letters"])
            assert untagged >= (2 if none_case else 1)


def test_late_conflict_evicts_saved_example(tmp_path):
    import io
    def rows(split, seed=0):
        buf = io.BytesIO()
        Image.new("RGB", (800, 600), "white").save(buf, "PNG")
        for n in range(12):
            kids = grid(8)
            r = make_row(kids, kids[n % 3 if n != 6 else 5], task=f"Task {n if n != 6 else 0}")
            yield {**r, "app_name": f"{split}.{n if n != 6 else 0}", "image_cropped": {"bytes": buf.getvalue()}, "source": str(n)}
    recs = dp.build(tmp_path, 1, 0, 9, none_fraction=0, rows_fn=rows, batch_rows=4, log=lambda *_: None)
    assert "Task 0" not in {r["task"] for r in recs["test"]} and len(recs["test"]) == 9
    for split, rs in recs.items():
        assert {p.name for p in (tmp_path / split).glob("*.png")} == {r["file_name"] for r in rs}


def test_title_bar_close_button_makes_close_tasks_ambiguous():
    close = node("c", "empty-name-AXButton", 6, 6, 16, 16, role_description="close button")
    kids = grid() + [close]
    with pytest.raises(dp.Skip, match="window_button"):
        dp.analyze_row(make_row(kids, kids[0], task="Close the export window"))
    assert not dp.analyze_row(make_row(kids, kids[0], task="Dismiss the message"))["can_be_none"]
    assert dp.analyze_row(make_row(kids, kids[0], task="Save the file"))["can_be_none"]
    assert dp.analyze_row(make_row(kids, close, task="Close the window"))["target"]["node"]["id"] == "c"
