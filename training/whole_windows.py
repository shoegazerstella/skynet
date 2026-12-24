"""Speed and accuracy on whole windows, as the assistant sees them: every element is a candidate, in several rounds.

  python training/whole_windows.py fetch --n 50          save crowded windows from validation apps
  python training/whole_windows.py score --model decision_model_mlx
"""
from __future__ import annotations

import argparse
import collections
import io
import pickle
import random
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant"))
import data_prep as dp

FILE = Path("data/windows.pkl")


def fetch(n, least=25, per_app=3, max_side=1280, seconds=100):
    import assist
    apps, out, end = collections.Counter(), [], time.time() + seconds
    for row in dp.stream_rows("train", seed=11):
        if time.time() > end or len(out) >= n:
            break
        if dp.app_side(row["app_name"]) != "val" or apps[row["app_name"]] >= per_app:
            continue
        try:
            info = dp.analyze_row(row)
        except dp.Skip:
            continue
        window, items, texts = assist.find_candidates(dp.parse_blob(row["accessibility"]))
        target = info["target"]["box"]
        if len(items) < least or not any(dp.iou(i["box"], target) > 0.7 for i in items):
            continue
        img = dp.fit_image(Image.open(io.BytesIO(row["image_cropped"]["bytes"])), max_side)
        apps[row["app_name"]] += 1
        out.append({"task": row["task"].strip(), "app": row["app_name"], "image": img, "window": window, "texts": texts,
                    "items": [{"box": i["box"]} for i in items], "target": target})
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_bytes(pickle.dumps(out))
    print(f"{len(out)} windows, {len(apps)} apps, {sum(len(w['items']) for w in out) / max(1, len(out)):.0f} elements each")


def score(name, limit=None):
    import assist
    from mlx_model import DecisionModel, Guard
    guard, dm = Guard(), DecisionModel(name)
    windows = pickle.loads(FILE.read_bytes())[:limit]
    right = rounds = sure = sure_right = 0
    start = time.time()
    for w in windows:
        choice, confidence, log = assist.choose(w["image"], w["window"], w["items"], w["texts"],
                                                assist.make_score(dm, w["task"]), random.Random(0))
        ok = choice is not None and dp.iou(choice["box"], w["target"]) > 0.7
        right, rounds = right + ok, rounds + log["rounds"]
        if choice is not None and confidence >= 0.7:
            sure, sure_right = sure + 1, sure_right + ok
    guard.check()
    n = len(windows)
    print(f"{n} windows: right {right / n:.0%}, {rounds / n:.1f} rounds, {(time.time() - start) / n:.1f} s each")
    print(f"at 70% confidence or more: {sure_right} right of {sure}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["fetch", "score"])
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--model", default="decision_model_mlx")
    a = p.parse_args()
    fetch(a.n) if a.what == "fetch" else score(a.model, a.n)
