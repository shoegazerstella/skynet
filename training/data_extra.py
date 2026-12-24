"""Extra training examples from MacPaw's Screen2AX, in the same format as data_prep.py.

  Screen2AX-Task: short commands ("zoom out") with the box of the right element.
  Screen2AX-Tree: the same screenshots with their accessibility tree, needed for the letter tags.

Only for training. Screens that may belong to an app of the validation or test set are left out,
so those two sets stay unseen. Both sources are Apache-2.0.
"""
from __future__ import annotations

import collections
import io
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

import data_prep as dp
from data_prep import NONE, Skip

SOURCES = {     # repository: (fixed version, number of files)
    "macpaw-research/Screen2AX-Task": ("e721f729d22db7e38d2a0359bce8fe77037d6ab0", 3),
    "macpaw-research/Screen2AX-Tree": ("be62204c771ab82b40640252408d1e98102abf0c", 2),
}
# Parts of bundle ids that say nothing about which app it is.
GENERIC = {"apps", "application", "software", "maccatalyst", "macos", "free", "lite", "store", "tools", "tool",
           "main", "mobile", "universal", "foundation", "games", "game", "soft", "studio", "company", "window",
           "document", "documents", "note", "notes", "timer", "template", "templates", "editor", "icon", "server"}


def download(repo):
    """Rows of one source, through the Hugging Face cache."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    revision, n = SOURCES[repo]
    def get(i):
        path = hf_hub_download(repo, f"data/train-{i:05d}-of-{n:05d}.parquet", repo_type="dataset", revision=revision)
        return pq.read_table(path).to_pylist()
    with ThreadPoolExecutor(n) as pool:
        return [row for part in pool.map(get, range(n)) for row in part]


def signature(img):
    """Small gray copy, to recognise the same screen in two files."""
    return np.asarray(img.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32)


def signatures(blobs, workers=4):
    def one(blob):
        with Image.open(io.BytesIO(blob)) as img:
            return img.width / img.height, signature(img)
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, blobs))


def difference(a, b):
    """Mean gray difference (0-255). Infinite when the shapes differ."""
    return float(np.abs(a[1] - b[1]).mean()) if abs(a[0] / b[0] - 1) < 0.02 else float("inf")


def screen_words(tree):
    """Every label in the window as one padded string, for whole-word searches."""
    labels = []
    for item in dp.flatten(tree):
        n = item["node"]
        labels += [n.get("name"), n.get("description"), n.get("value")]
    return " " + " | ".join(dp.norm_text(l) for l in labels if isinstance(l, str)) + " "


def tree_words(row):
    return screen_words({**dp.parse_blob(row["accessibility"]), "position": "0;0"})


def id_words(app):
    """Useful words of a bundle id: "net.ankiweb.dtop" -> {"ankiweb", "dtop"}."""
    out = set()
    for part in re.split(r"[^A-Za-z0-9]+", app):
        pieces = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", part)
        out |= {part.lower(), *(p.lower() for p in pieces)}
    return {w for w in out if len(w) >= 4 and w not in GENERIC}


def mentions(title, words, apps, common=frozenset()):
    """The first held-out app this window may belong to, or None. Apps are known only by bundle id, so a
    shared word in the title is enough, and so is a word inside the window unless it is `common`."""
    title_words = {w for w in dp.norm_text(title).split() if len(w) >= 4 and w not in GENERIC}
    for app in apps:
        for w in id_words(app):
            if any(t.startswith(w) or w.startswith(t) for t in title_words) or (len(w) >= 6 and w not in common and f" {w} " in words):
                return app
    return None


def fits(full, box):
    """The boxes were drawn by eye, often around just the icon or text inside a control. Accept a
    near-equal box, or one that lies inside a control that is not much larger."""
    if dp.iou(full, box) > 0.7:
        return True
    return dp.overlap(full, box) > 0.85 * dp.area(box) and dp.area(full) < 12 * dp.area(box)


def tree_agrees(boxes, items):
    """False when the tree describes another state of the window: few boxes fall on any element."""
    solid = [i["full"] for i in items if i["full"] and i["role"] not in ("AXGroup", "AXWindow", "AXScrollArea")]
    return sum(any(fits(f, b) for f in solid) for b in boxes) >= 0.6 * len(boxes)


def analyze(command, box, tree, items, window):
    """Like data_prep.analyze_row, for a command and a target box in window points."""
    hits = [i for i in items if i["full"] and i["role"] in dp.INTERACTIVE and fits(i["full"], box)]
    if not hits:
        raise Skip("target_not_found")
    target = max(hits, key=lambda i: dp.iou(i["full"], box))
    if not dp.usable(target, window):
        raise Skip("target_not_interactive_or_visible")
    if dp.covered(target, items):
        raise Skip("target_covered")
    pool = [i for i in items if i is target or (dp.usable(i, window) and not dp.covered(i, items))]
    others = dp.dedupe(pool, target)[1:]
    mine = dp.node_labels(target["node"])
    if any(mine & dp.node_labels(o["node"]) for o in others):
        raise Skip("target_has_twin")
    if len(others) < dp.MIN_CANDIDATES:
        raise Skip("too_few_candidates")
    ambiguous, unsafe_none = dp.window_button_conflict(command, target, others)
    if ambiguous:
        raise Skip("window_button_also_fits")
    return {"window": window, "target": target, "others": others,
            "texts": [i["box"] for i in items if i["role"] in dp.TEXT_ROLES and i["box"]],
            "can_be_none": bool(mine) and not unsafe_none and not any(dp.same_meaning(target, o) for o in others)}


def build_extra(out_dir, held_out, n=1000, per_screen=5, none_fraction=0.12, max_side=1280, seed=3407,
                tasks=None, trees=None, log=print):
    """Write up to `n` training examples. `held_out` are the validation and test records of data_prep."""
    out_dir = Path(out_dir)
    folder = out_dir / "train"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("extra_*.png"):
        old.unlink()
    tasks = tasks if tasks is not None else download("macpaw-research/Screen2AX-Task")
    trees = trees if trees is not None else download("macpaw-research/Screen2AX-Tree")
    stats, rng = collections.Counter(rows_read=len(tasks)), random.Random(f"{seed}extra")

    # Rows with the same screenshot belong together.
    screens = collections.defaultdict(list)
    for row in tasks:
        screens[row["image"]["bytes"]].append(row)
    task_sigs, tree_sigs = signatures(list(screens)), signatures([t["image"]["bytes"] for t in trees])
    held_sigs = signatures([Path(r["path"]).read_bytes() for r in held_out])
    held_apps = sorted({r["app_name"] for r in held_out})
    log(f"Screen2AX: {len(tasks)} commands on {len(screens)} screenshots")

    # Words found in more than 1% of the windows are ordinary interface words, not app names.
    seen_in = collections.Counter(w for t in trees for w in set(tree_words(t).split()))
    common = {w for w, c in seen_in.items() if c > 0.01 * len(trees)}

    queues = []
    for (blob, rows), sig in zip(screens.items(), task_sigs):
        distance, k = min((difference(sig, t), i) for i, t in enumerate(tree_sigs))
        if distance > 1.5:
            stats["skip:no_matching_tree"] += len(rows)
            continue
        # Letter tags change the held-out images a little, so this limit is looser.
        if min((difference(sig, h) for h in held_sigs), default=float("inf")) < 6:
            stats["skip:screen_like_held_out"] += len(rows)
            continue
        tree = dp.parse_blob(trees[k]["accessibility"])
        try:
            width, height = dp.pair(tree["size"])
        except (KeyError, ValueError):
            stats["skip:bad_window"] += len(rows)
            continue
        if mentions(tree.get("name") or "", tree_words(trees[k]), held_apps, common):
            stats["skip:held_out_app"] += len(rows)
            continue
        window = (0.0, 0.0, width, height)          # children are already window-relative
        items = dp.flatten({**tree, "position": "0;0"})
        in_points = []
        for row in rows:
            sx, sy = width / row["image_width"], height / row["image_height"]
            in_points.append((row["x1"] * sx, row["y1"] * sy, row["x2"] * sx, row["y2"] * sy))
        if abs(width / height / sig[0] - 1) > 0.03 or not tree_agrees(in_points, items):
            stats["skip:tree_does_not_fit_screen"] += len(rows)
            continue
        boxes, good = collections.defaultdict(set), []
        for row, box in zip(rows, in_points):
            command = " ".join((row["command"] or "").split())
            if not command:
                stats["skip:empty_task"] += 1
                continue
            try:
                info = analyze(command, box, tree, items, window)
            except Skip as e:
                stats[f"skip:{e}"] += 1
                continue
            boxes[dp.norm_text(command)].add(tuple(round(v) for v in info["target"]["full"]))
            good.append((command, info))
        queue, used = [], set()
        rng.shuffle(good)
        for command, info in good:
            where = tuple(round(v) for v in info["target"]["full"])
            if len(boxes[dp.norm_text(command)]) > 1:
                stats["skip:task_ambiguous"] += 1
            elif where in used:                      # one command for each element is enough
                stats["skip:same_target"] += 1
            else:
                used.add(where)
                queue.append((command, info))
        if queue:
            queues.append((blob, dp.norm_text(tree.get("name") or ""), queue, k))

    # One example per screen at a time, so a small n still covers every screen.
    rng.shuffle(queues)
    records, taken = [], collections.Counter()
    zeros_wanted = round(n * none_fraction)
    zeros = 0
    while len(records) < n:
        progress = False
        for q, (blob, name, queue, k) in enumerate(queues):
            while queue and taken[q] < per_screen and len(records) < n:
                command, info = queue.pop()
                want_none = info["can_be_none"] and zeros < zeros_wanted and rng.random() < none_fraction * 2.5
                try:
                    with Image.open(io.BytesIO(blob)) as raw:
                        img, rec = dp.make_example(info, raw, rng, want_none, max_side)
                except Skip as e:
                    stats[f"skip:{e}"] += 1
                    continue
                file_name = f"extra_{len(records):04d}.png"
                img.save(folder / file_name)
                zeros += want_none
                taken[q] += 1
                records.append({"file_name": file_name, "task": command, **rec,
                                "app_name": f"Screen2AX: {name or 'unnamed window'}", "source": f"screen2ax-tree/{k}"})
                progress = True
                break
        if not progress:
            break
    stats["kept"], stats["screens_used"], stats["answer_0"] = len(records), len(taken), zeros
    with open(folder / "metadata.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "stats.json").write_text(json.dumps(dict(stats.most_common()), indent=2))
    dp.check({"train": records})
    log(json.dumps(dict(stats.most_common()), indent=2))
    return records
