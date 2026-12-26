"""Build a "which letter do I click?" dataset from macpaw-research/GUIrilla-Task.

Each example is a macOS window screenshot with letter tags on interactive elements,
plus a task. The answer is one letter (A-X), or "0" when the right element has no tag.

Facts about the raw data, checked on real rows, that this parser relies on:
  * `element_data` is sometimes JSON and sometimes a Python dict repr.
  * Nodes may have no `id`; `bbox` may be "" (use `position` + `size` instead).
  * Coordinates are window-relative points; retina screenshots are 2x larger.
  * The click in `action` is absolute in some rows and window-relative in others.

The source data is CC-BY-NC-4.0: non-commercial use only.
This module only draws on images. It never clicks anything.
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import io
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = "macpaw-research/GUIrilla-Task"
COLUMNS = ["app_name", "task", "action", "image_cropped", "accessibility", "element_data"]
N_SHARDS = {"train": 96, "test": 5}
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWX"
NONE = "0"
MAX_CANDIDATES = len(LETTERS)
MIN_CANDIDATES = 3
MIN_SIDE_PT = 7        # ignore elements thinner than this, in window points
MIN_SIDE_PX = 7        # same, after the image has been downscaled
MAX_AREA_FRACTION = 0.4

INTERACTIVE = {
    "AXButton", "AXRadioButton", "AXCheckBox", "AXPopUpButton", "AXMenuButton", "AXMenuItem",
    "AXMenuBarItem", "AXLink", "AXTextField", "AXSecureTextField", "AXSearchField", "AXTextArea",
    "AXComboBox", "AXSlider", "AXDisclosureTriangle", "AXIncrementor", "AXColorWell", "AXSwitch",
    "AXToggle", "AXTab", "AXDateTimeArea",
}
OVERLAYS = {"AXSheet", "AXPopover", "AXDialog", "AXMenu"}
CLIPPERS = {"AXScrollArea", "AXWindow", "AXSheet", "AXPopover"}
TEXT_ROLES = {"AXStaticText", "AXHeading"}

PROMPT = (
    "This is a screenshot of a macOS window. Some interactive elements are marked with a letter tag; "
    "each tag sits next to the element outlined in the same color.\n"
    "Task: {task}\n"
    "Which element should be clicked to do the task? Answer with its letter only. "
    "If the right element has no tag, answer 0."
)
NAMED = "The marked elements, as the app describes them:\n{lines}\n"      # optional, before the question
MAX_NAME = 50          # characters of a name in the prompt


# ---------------------------------------------------------------- parsing

def parse_blob(text):
    """Parse JSON, falling back to a Python literal (both occur in the dataset)."""
    try:
        return json.loads(text)
    except ValueError:
        return ast.literal_eval(text)


def pair(value):
    a, b = str(value).split(";")
    return float(a), float(b)


def as_box(value):
    if isinstance(value, (list, tuple)) and len(value) == 4:
        x0, y0, x1, y1 = map(float, value)
        if x1 > x0 and y1 > y0:
            return x0, y0, x1, y1
    return None


def node_box(node):
    """Window-relative box. Uses `bbox`, or `position` + `size` when bbox is empty."""
    box = as_box(node.get("bbox"))
    if box:
        return box
    try:
        (x, y), (w, h) = pair(node["position"]), pair(node["size"])
    except (KeyError, ValueError):
        return None
    return (x, y, x + w, y + h) if w > 0 and h > 0 else None


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersect(a, b):
    r = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return r if r[2] > r[0] and r[3] > r[1] else None


def overlap(a, b):
    r = intersect(a, b)
    return area(r) if r else 0.0


def iou(a, b):
    i = overlap(a, b)
    return i / (area(a) + area(b) - i) if i else 0.0


def containment(a, b):
    """Shared area as a fraction of the smaller box."""
    return overlap(a, b) / max(1e-9, min(area(a), area(b)))


def norm_text(value):
    return " ".join(re.findall(r"\w+", str(value).lower().replace("_", " ")))


def node_labels(node):
    """Human-readable labels of a node (used only for ambiguity checks; describe() makes the text for the prompt)."""
    out = set()
    name = node.get("name") or ""
    if not str(name).startswith("empty-name"):
        out.add(norm_text(name))
    out.add(norm_text(node.get("description") or ""))
    if isinstance(node.get("value"), str) and len(node["value"]) < 80:
        out.add(norm_text(node["value"]))
    if norm_text(node.get("role_description") or "") in WINDOW_BUTTONS:
        out.add(norm_text(node["role_description"]))
    out.discard("")
    return out


def spoken_name(node):
    """The name to show for a node: its own, or the first text inside it. "" when the app gives none."""
    def clean(value):
        value = " ".join(str(value or "").replace("_", " ").split())     # the dataset has _ for spaces
        return "" if value.startswith(("empty-name", "empty name")) or not re.search(r"\w", value) else value

    keys = ["name", "description"]
    if node.get("role") in TEXT_ROLES | {"AXTextField", "AXSearchField", "AXTextArea", "AXComboBox", "AXPopUpButton"}:
        keys.append("value")                         # elsewhere the value is a state, such as 0 or 1
    for key in keys:
        if isinstance(node.get(key), str) and clean(node[key]):
            return clean(node[key])
    for child in node.get("children") or []:
        found = spoken_name(child) if isinstance(child, dict) and not node.get("secure") else ""
        if found:
            return found
    return ""


def describe(node):
    """One element in words for the prompt: `button "Share"`, or `button` without a name.

    Apps and web pages choose these names, so a name must never become a control token, such as <|im_end|> or <think>.
    """
    role = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(node.get("role") or "").removeprefix("AX")).lower()
    said = norm_text(node.get("role_description") or "")
    if said in WINDOW_BUTTONS:
        return said
    name = spoken_name(node).replace('"', "'")
    if len(name) > MAX_NAME:
        name = name[:MAX_NAME - 1].rstrip() + "…"
    return re.sub(r"<(?=[|/A-Za-z])", "< ", f'{role} "{name}"' if name else role)


def flatten(tree):
    """Depth-first list of {node, box (visible part), full, role, path, order}."""
    window = node_box(tree)
    out = []

    def visit(node, clip, path):
        full = node_box(node)
        box = None
        if full:
            box = intersect(full, clip)
            if node.get("bbox") not in ("", None):   # crawler computed visibility: trust it
                vis = as_box(node.get("visible_bbox"))
                box = intersect(vis, clip) if (vis and box) else None
        me = len(out)
        out.append({"node": node, "box": box, "full": full, "role": node.get("role"),
                    "path": path, "order": me})
        if node.get("role") in CLIPPERS and full:
            clip = intersect(full, clip) or (0, 0, 0, 0)
        for child in node.get("children") or []:
            if isinstance(child, dict):
                visit(child, clip, path + (me,))

    visit(tree, window, ())
    return out


def covered(item, items):
    """True if a sheet/popover/menu that does not contain the item is drawn over its center."""
    x, y = (item["box"][0] + item["box"][2]) / 2, (item["box"][1] + item["box"][3]) / 2
    for o in items:
        if o["role"] in OVERLAYS and o["box"] and o["order"] not in item["path"] and o is not item:
            b = o["box"]
            if b[0] <= x <= b[2] and b[1] <= y <= b[3]:
                return True
    return False


class Skip(Exception):
    """Raised with a short reason when a row cannot give a clean example. May carry the tag that did not fit."""

    def __str__(self):
        return str(self.args[0]) if self.args else ""


def find_target(element, items):
    """Match by id first, then by box. Raises Skip when missing or ambiguous."""
    wanted = node_box(element)
    if wanted is None:
        raise Skip("target_no_box")
    eid = element.get("id")
    hits = [i for i in items if eid and i["node"].get("id") == eid]
    if not hits:
        hits = [i for i in items if i["full"] and i["role"] == element.get("role")
                and iou(i["full"], wanted) > 0.9]
    if not hits:
        raise Skip("target_not_found")
    if any(h["full"] is None or iou(h["full"], hits[0]["full"]) < 0.9 for h in hits if hits[0]["full"]):
        raise Skip("target_ambiguous")
    if hits[0]["full"] is None or iou(hits[0]["full"], wanted) < 0.8:
        raise Skip("target_box_mismatch")
    return hits[0]


def click_matches(action, element, tree):
    """The recorded click must be in the target, read as absolute or window-relative."""
    nums = re.findall(r"-?\d+(?:\.\d+)?", action)
    if len(nums) < 2:
        return False
    x, y = float(nums[0]), float(nums[1])
    b = node_box(element)
    try:
        ox, oy = pair(tree["absolute_position"])
    except (KeyError, ValueError):
        ox = oy = 0.0
    return any(b[0] - 3 <= px <= b[2] + 3 and b[1] - 3 <= py <= b[3] + 3
               for px, py in ((x, y), (x - ox, y - oy)))


def usable(item, window):
    b = item["box"]
    if item["role"] not in INTERACTIVE or not b or not item["full"]:
        return False
    if min(b[2] - b[0], b[3] - b[1]) < MIN_SIDE_PT or area(b) > MAX_AREA_FRACTION * area(window):
        return False
    return area(b) >= 0.5 * area(item["full"])       # mostly visible


def dedupe(items, target):
    """Drop nested/overlapping duplicates. Anything overlapping the target goes with it,
    so removing the target later cannot leave an equivalent element behind."""
    kept = [target]
    for it in sorted((i for i in items if i is not target), key=lambda i: area(i["box"])):
        if all(containment(it["box"], k["box"]) < 0.3 for k in kept):
            kept.append(it)
    return kept


def same_meaning(a, b):
    """Conservative: equal labels, or one label's words contained in the other's."""
    for x in node_labels(a["node"]):
        for y in node_labels(b["node"]):
            if x == y or set(x.split()) <= set(y.split()) or set(y.split()) <= set(x.split()):
                return True
    return False


WINDOW_BUTTONS = {"close button", "minimize button", "full screen button", "zoom button"}
WINDOW_VERBS = {"close", "dismiss", "exit", "quit", "minimize", "maximize", "zoom", "hide", "cancel", "fullscreen"}


def window_button_conflict(task, target, others):
    """The title-bar buttons can also do tasks such as "Close the export window".
    Returns (ambiguous even with the target tagged, ambiguous once the target is untagged)."""
    def is_button(i):
        return norm_text(i["node"].get("role_description") or "") in WINDOW_BUTTONS
    words = set(norm_text(task).split())
    if is_button(target) or not any(is_button(o) for o in others) or not words & WINDOW_VERBS:
        return False, False
    return bool(words & {"window", "app", "application"}), True


def analyze_row(row):
    """Validate a raw row (no image needed). Returns target and distractors in window points."""
    if not row["action"].startswith("left click"):
        raise Skip("not_left_click")
    if not (row["task"] or "").strip():
        raise Skip("empty_task")
    try:
        tree, element = parse_blob(row["accessibility"]), parse_blob(row["element_data"])
    except (ValueError, SyntaxError, RecursionError):
        raise Skip("unparseable")
    window = node_box(tree)
    if window is None or abs(window[0]) > 1 or abs(window[1]) > 1:
        raise Skip("bad_window")
    items = flatten(tree)
    target = find_target(element, items)
    if not usable(target, window):
        raise Skip("target_not_interactive_or_visible")
    if covered(target, items):
        raise Skip("target_covered")
    if not click_matches(row["action"], element, tree):
        raise Skip("click_outside_target")
    pool = [i for i in items if i is target or (usable(i, window) and not covered(i, items))]
    pool = dedupe(pool, target)
    others = pool[1:]
    mine = node_labels(target["node"])
    if any(mine & node_labels(o["node"]) for o in others):
        raise Skip("target_has_twin")
    if len(others) < MIN_CANDIDATES:      # leaves enough tags even when the target is removed
        raise Skip("too_few_candidates")
    ambiguous, unsafe_none = window_button_conflict(row["task"], target, others)
    if ambiguous:
        raise Skip("window_button_also_fits")
    return {
        "window": window, "target": target, "others": others,
        "texts": [i["box"] for i in items if i["role"] in TEXT_ROLES and i["box"]],
        "can_be_none": bool(mine) and not unsafe_none and not any(same_meaning(target, o) for o in others),
    }


# ---------------------------------------------------------------- drawing

COLORS = ["#c4001a", "#0047c2", "#00702b", "#8a00b8", "#a34700", "#00697a", "#b8006b", "#3d3d3d"]


def load_font(size):
    for name in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def fit_image(img, max_side):
    """Downscale so the long side is at most max_side. Never upscales."""
    img = img.convert("RGB")
    ratio = min(1.0, max_side / max(img.size))
    if ratio < 1:
        img = img.resize((max(1, round(img.width * ratio)), max(1, round(img.height * ratio))), Image.LANCZOS)
    return img


def scale_boxes(boxes, window, size):
    """Window points -> image pixels (image width / window width)."""
    sx, sy = size[0] / (window[2] - window[0]), size[1] / (window[3] - window[1])
    if abs(sx / sy - 1) > 0.03:
        raise Skip("aspect_mismatch")
    return [(b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy) for b in boxes]


def tag_spots(b, w, h, gap=2):
    """Possible top-left corners for a w x h tag, all outside box b."""
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    xs = (b[0], cx - w / 2, b[2] - w)
    ys = (cy - h / 2, b[1], b[3] - h)
    spots = [(b[0] - w - gap, y) for y in ys] + [(b[2] + gap, y) for y in ys]
    spots += [(x, b[1] - h - gap) for x in xs] + [(x, b[3] + gap) for x in xs]
    return spots


def draw_tags(img, tagged, texts, untagged=(), keep_clear=None):
    """Outline every element and put its letter next to it, avoiding text, icons and other tags.
    `untagged` are other controls to avoid; `keep_clear` must stay fully readable."""
    size = 17 if max(img.size) > 600 else 15
    font = load_font(size)
    w, h = size + 3, size + 3
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    edges = np.zeros_like(gray)
    edges[:, 1:] += np.abs(np.diff(gray, axis=1)) > 24
    edges[1:, :] += np.abs(np.diff(gray, axis=0)) > 24
    integral = np.pad(np.clip(edges, 0, 1), ((1, 0), (1, 0))).cumsum(0).cumsum(1)

    def ink(b):
        x0, y0, x1, y1 = (int(max(0, v)) for v in b)
        x1, y1 = min(x1, img.width), min(y1, img.height)
        return integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]

    placed = {}
    boxes = [b for _, b in tagged]
    # The most crowded elements choose first.
    order = sorted(range(len(tagged)), key=lambda i: -sum(
        overlap((b[0] - w, b[1] - h, b[2] + w, b[3] + h), boxes[i]) > 0 for b in boxes))
    for i in order:
        best = None
        for x, y in tag_spots(boxes[i], w, h):
            x, y = min(max(0, x), img.width - w), min(max(0, y), img.height - h)
            spot = (x, y, x + w, y + h)
            cost = 10 * sum(overlap(spot, p) for p in placed.values())
            cost += 4 * overlap(spot, boxes[i])
            cost += 3 * sum(overlap(spot, t) for t in texts)
            cost += 2 * sum(overlap(spot, b) for j, b in enumerate(boxes) if j != i)
            cost += 2 * sum(overlap(spot, u) for u in untagged)
            cost += 20 * overlap(spot, keep_clear) if keep_clear else 0
            cost += 1.5 * ink(spot)
            if best is None or cost < best[0]:
                best = (cost, spot)
        placed[i] = best[1]
        if any(overlap(best[1], p) > 0.15 * w * h for j, p in placed.items() if j != i):
            raise Skip("tags_too_crowded", i)
        if sum(overlap(best[1], t) for t in texts) + overlap(best[1], boxes[i]) > 0.25 * w * h:
            raise Skip("tag_covers_text", i)
        if keep_clear and overlap(best[1], keep_clear) > 0:
            raise Skip("tag_covers_untagged_target")

    out = img.copy()
    d = ImageDraw.Draw(out)
    for i, (_, b) in enumerate(tagged):
        d.rectangle([b[0] - 1, b[1] - 1, b[2] + 1, b[3] + 1], outline=COLORS[i % len(COLORS)], width=1)
    for i, (letter, _) in enumerate(tagged):
        s = placed[i]
        d.rectangle(s, fill=COLORS[i % len(COLORS)], outline="white")
        d.text(((s[0] + s[2]) / 2, (s[1] + s[3]) / 2), letter, font=font, fill="white", anchor="mm")
    return out


def make_example(info, img, rng, none_case=False, max_side=1024):
    """Pick candidates, shuffle letters, draw. Returns (image, record)."""
    img = fit_image(img, max_side)
    target, others = info["target"], list(info["others"])
    if none_case and not info["can_be_none"]:
        raise Skip("none_case_not_safe")
    rng.shuffle(others)
    # Always leave some distractors untagged. Otherwise "one control has no tag" would give away "0".
    spare = max(1, round(len(others) * rng.uniform(0.1, 0.4)))
    others = others[:max(MIN_CANDIDATES - 1, len(others) - spare)]
    chosen = others[:MAX_CANDIDATES] if none_case else [target] + others[:MAX_CANDIDATES - 1]
    rng.shuffle(chosen)
    letters = rng.sample(LETTERS, len(chosen))
    boxes = scale_boxes([c["box"] for c in chosen], info["window"], img.size)
    if any(min(b[2] - b[0], b[3] - b[1]) < MIN_SIDE_PX for b in boxes):
        raise Skip("element_too_small")
    texts = scale_boxes(info["texts"], info["window"], img.size)
    left_out = [o["box"] for o in info["others"] if not any(o is c for c in chosen)]
    left_out = scale_boxes(left_out, info["window"], img.size)
    target_px = scale_boxes([target["box"]], info["window"], img.size)[0]
    out = draw_tags(img, list(zip(letters, boxes)), texts, left_out, target_px if none_case else None)
    answer = NONE if none_case else letters[[c is target for c in chosen].index(True)]
    return out, {
        "answer": answer, "letters": sorted(letters),
        "boxes": {l: [round(v, 1) for v in b] for l, b in zip(letters, boxes)},
        "target_box": [round(v, 1) for v in target_px],
        "names": {l: describe(c["node"]) for l, c in zip(letters, chosen)},
    }


# ---------------------------------------------------------------- reading and splitting

def stream_rows(split, seed=0, max_groups=None, workers=6, repo=REPO, n_shards=None, label=None):
    """Yield raw rows from many shards. `label` replaces the split name in each row's `source`. Reads one ~50-row group at a time over HTTP and only
    the needed columns, so the full-screen `image` column is never downloaded."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    from concurrent.futures import ThreadPoolExecutor
    n_shards = n_shards or N_SHARDS[split]
    shards = list(range(n_shards))
    random.Random(seed).shuffle(shards)

    def read(job):
        group, s = job
        path = f"datasets/{repo}/data/{split}-{s:05d}-of-{n_shards:05d}.parquet"
        with HfFileSystem().open(path, block_size=2 ** 20) as f:
            pf = pq.ParquetFile(f)
            if group >= pf.metadata.num_row_groups:
                return None
            rows = pf.read_row_group(group, columns=COLUMNS).to_pylist()
        for i, row in enumerate(rows):
            row["source"] = f"{label or split}-{s:05d}/{group}/{i}"
        return rows

    done = 0
    with ThreadPoolExecutor(workers) as pool:
        for group in range(100):
            found = False
            for k in range(0, len(shards), workers):
                for rows in pool.map(read, [(group, s) for s in shards[k:k + workers]]):
                    if rows is None:
                        continue
                    found = True
                    yield from rows
                    done += 1
                    if max_groups and done >= max_groups:
                        return
            if not found:
                return


def app_side(app, val_fraction=0.25):
    """Stable train/val assignment, so an app can never be in both."""
    return "val" if int(hashlib.md5(app.encode()).hexdigest(), 16) % 1000 < val_fraction * 1000 else "train"


def none_flags(n, fraction, rng):
    k = round(n * fraction)
    flags = [True] * k + [False] * (n - k)
    rng.shuffle(flags)
    return flags


def build(out_dir, n_train=500, n_val=100, n_test=100, none_fraction=0.12, max_side=1024,
          per_app=5, seed=3407, rows_fn=stream_rows, batch_rows=400, log=print):
    out_dir = Path(out_dir)
    stats = collections.Counter()
    records = {}
    for source, wanted in (("train", {"train": n_train, "val": n_val}), ("test", {"test": n_test})):
        flags = {s: none_flags(n, none_fraction, random.Random(f"{seed}{s}")) for s, n in wanted.items()}
        got = {s: [] for s in wanted}
        need = {s: {True: sum(f), False: len(f) - sum(f)} for s, f in flags.items()}
        apps, task_targets, seen_images = collections.Counter(), {}, set()
        rng = random.Random(f"{seed}{source}")
        buffer, saved = [], collections.Counter()
        for side in wanted:                    # remove images left by an earlier build
            for old in (out_dir / side).glob(f"{side}_*.png"):
                old.unlink()

        def process(rows):
            good = []
            for row in rows:
                stats["rows_read"] += 1
                try:
                    info = analyze_row(row)
                except Skip as e:
                    stats[f"skip:{e}"] += 1
                    continue
                key = (row["app_name"], norm_text(row["task"]))
                box = tuple(round(v) for v in info["target"]["full"])
                task_targets.setdefault(key, set()).add(box)
                good.append((row, info, key))
            # A later batch can reveal that a saved task has two different targets: drop it.
            for side, recs in got.items():
                for r in [r for r in recs if len(task_targets[r["app_name"], norm_text(r["task"])]) > 1]:
                    recs.remove(r)
                    (out_dir / side / r["file_name"]).unlink()
                    need[side][r["answer"] == NONE] += 1
                    apps[r["app_name"]] -= 1
                    stats["skip:task_ambiguous"] += 1
            for row, info, key in good:
                app = row["app_name"]
                side = "test" if source == "test" else app_side(app)
                if sum(need[side].values()) == 0:
                    stats["skip:split_full"] += 1
                    continue
                if len(task_targets[key]) > 1:     # same words, different targets
                    stats["skip:task_ambiguous"] += 1
                    continue
                if apps[app] >= per_app:
                    stats["skip:app_cap"] += 1
                    continue
                dup = (key, tuple(round(v) for v in info["target"]["full"]))
                if dup in seen_images:
                    stats["skip:duplicate"] += 1
                    continue
                left = need[side]
                none_case = info["can_be_none"] and rng.random() < left[True] / max(1, sum(left.values())) * 1.5
                if left[none_case] == 0:
                    none_case = not none_case
                if none_case and not info["can_be_none"]:
                    stats["skip:only_none_cases_left"] += 1
                    continue
                try:
                    raw = Image.open(io.BytesIO(row["image_cropped"]["bytes"]))
                    img, rec = make_example(info, raw, rng, none_case, max_side)
                except Skip as e:
                    stats[f"skip:{e}"] += 1
                    continue
                seen_images.add(dup)
                apps[app] += 1
                left[none_case] -= 1
                name = f"{side}_{saved[side]:04d}.png"
                saved[side] += 1
                stats["kept"] += 1
                (out_dir / side).mkdir(parents=True, exist_ok=True)
                img.save(out_dir / side / name)
                got[side].append({"file_name": name, "task": row["task"].strip(), **rec,
                                  "app_name": app, "source": row["source"]})

        for row in rows_fn(source, seed=seed):
            buffer.append(row)
            if len(buffer) >= batch_rows:
                process(buffer)
                buffer = []
                log(f"{source}: read {stats['rows_read']} rows, kept " +
                    ", ".join(f"{s} {len(g)}/{wanted[s]}" for s, g in got.items()))
                if all(sum(n.values()) == 0 for n in need.values()):
                    break
        if buffer:
            process(buffer)
        for s, g in got.items():
            if len(g) < wanted[s]:
                raise RuntimeError(f"Only {len(g)}/{wanted[s]} usable examples for {s}")
            records[s] = g
    check(records)
    for s, recs in records.items():
        (out_dir / s).mkdir(parents=True, exist_ok=True)
        with open(out_dir / s / "metadata.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "stats.json").write_text(json.dumps(dict(stats.most_common()), indent=2))
    log(json.dumps(dict(stats.most_common()), indent=2))
    return records


def check(records):
    """Fail loudly if a dataset rule is broken."""
    names = list(records)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = {r["app_name"] for r in records[a]} & {r["app_name"] for r in records[b]}
            assert not shared, f"apps shared by {a} and {b}: {sorted(shared)[:5]}"
    for recs in records.values():
        for r in recs:
            assert len(r["letters"]) == len(set(r["letters"])) <= MAX_CANDIDATES
            assert r["answer"] == NONE or r["answer"] in r["letters"]
            if r["answer"] == NONE:
                assert all(containment(r["target_box"], b) < 0.35 for b in r["boxes"].values())


def load_split(data_dir, split, file="metadata.jsonl"):
    folder = Path(data_dir) / split
    out = []
    with open(folder / file) as f:
        for line in f:
            r = json.loads(line)
            r["path"] = str(folder / r["file_name"])
            out.append(r)
    return out


def prompt_for(record):
    """The text for the model. A record with `names` ({letter: description}) also lists the marked elements."""
    text = PROMPT.format(task=record["task"])
    if not record.get("names"):
        return text
    lines = "\n".join(f"{l}: {record['names'][l]}" for l in sorted(record["names"]))
    start, question = text.rsplit("Which element should be clicked", 1)
    return f"{start}{NAMED.format(lines=lines)}Which element should be clicked{question}"


def check_single_tokens(tokenizer):
    """Every letter and "0" must be exactly one token. Returns {symbol: token id}."""
    ids = {}
    for s in LETTERS + NONE:
        t = tokenizer.encode(s, add_special_tokens=False)
        assert len(t) == 1, f"{s!r} is {len(t)} tokens"
        ids[s] = t[0]
    assert len(set(ids.values())) == len(ids)
    return ids


def contact_sheet(records, path, cols=2, cell=(900, 700)):
    """One PNG with examples, task and expected answer, for checking by eye."""
    rows = (len(records) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell[0], rows * cell[1]), "white")
    d, font = ImageDraw.Draw(sheet), load_font(19)
    for i, r in enumerate(records):
        x, y = (i % cols) * cell[0], (i // cols) * cell[1]
        img = Image.open(r["path"]).convert("RGB")
        img.thumbnail((cell[0] - 20, cell[1] - 60), Image.LANCZOS)
        d.text((x + 10, y + 8), f"{r['task'][:75]}", font=font, fill="black")
        d.text((x + 10, y + 31), f"answer: {r['answer']}   app: {r['app_name']}", font=font, fill="#c4001a")
        sheet.paste(img, (x + 10, y + 56))
    sheet.save(path)
    return sheet


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default="data/prepared")
    p.add_argument("--max-side", type=int, default=1024)
    p.add_argument("--train", type=int, default=500)
    p.add_argument("--val", type=int, default=100)
    p.add_argument("--test", type=int, default=100)
    a = p.parse_args()
    recs = build(a.out, a.train, a.val, a.test, max_side=a.max_side)
    test = load_split(a.out, "test")
    none = [r for r in test if r["answer"] == NONE][:2]
    contact_sheet([r for r in test if r["answer"] != NONE][:4] + none, Path(a.out) / "preview.png")
