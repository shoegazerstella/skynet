import io

import data_more
import data_prep as dp
from PIL import Image
from test_data_prep import grid, make_row


def rows(names):
    """A stand-in for stream_rows: one row for each app name."""
    def fn(split, seed=0, label=None, **_):
        buf = io.BytesIO()
        Image.new("RGB", (800, 600), "white").save(buf, "PNG")
        for n, app in enumerate(names):
            kids = grid(8)
            yield {**make_row(kids, kids[n % 8], task=f"Task {n}"), "app_name": app,
                   "image_cropped": {"bytes": buf.getvalue()}, "source": f"{label or split}-00000/0/{n}"}
    return fn


SIDE = {s: [f"app.{i}" for i in range(200) if dp.app_side(f"app.{i}") == s] for s in ("train", "val")}
quiet = {"log": lambda *_: None}


def test_more_never_uses_held_out_apps_or_used_rows(tmp_path):
    a, b, c, d = SIDE["train"][:4]
    used = [{"source": "train-00000/0/0", "app_name": a}, {"source": "test-00000/0/9", "app_name": b}]
    stream = rows([a, a, b, SIDE["val"][0], c, d])
    got = data_more.build_more(tmp_path, 3, used, per_app=5, none_fraction=0, rows_fn=stream, **quiet)
    assert sorted(r["app_name"] for r in got) == sorted([a, c, d])
    assert "train-00000/0/0" not in {r["source"] for r in got}
    assert dp.load_split(tmp_path, "train")[0]["names"] == got[0]["names"]


def test_gold_is_a_test_set_with_names(tmp_path):
    got = data_more.build_gold(tmp_path, 4, none_fraction=0.25, rows_fn=rows(SIDE["train"][:6]), **quiet)
    assert len(got) == 4 and sum(r["answer"] == "0" for r in got) == 1
    assert all(r["source"].startswith("gold-") for r in got)
    for r in got:
        assert sorted(r["names"]) == r["letters"]


def test_the_name_of_an_untagged_target_is_not_in_the_list(tmp_path):
    got = data_more.build_gold(tmp_path, 4, none_fraction=1, rows_fn=rows(SIDE["train"][:6]), **quiet)
    for r in got:
        target = f'"Item{int(r["source"].split("/")[-1]) % 8}"'
        assert r["answer"] == "0" and target not in " ".join(r["names"].values())


def test_mix_names():
    records = [{"file_name": str(i), "names": {"A": "button"}} for i in range(100)]
    mixed = data_more.mix_names(records, 0.25)
    assert sum(r["names"] is None for r in mixed) == 25
    assert [r["file_name"] for r in mixed] == [r["file_name"] for r in records]
    assert mixed == data_more.mix_names(records, 0.25)
