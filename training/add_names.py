"""Add the names of the tagged elements to prepared examples, from the original rows. The images do not change.

  python training/add_names.py --data data/prepared_1280 --split val

Writes metadata_names.jsonl next to metadata.jsonl, with one more field: `names`, {letter: description}.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant"))
import data_prep as dp


def names_for(record, tree, size):
    """{letter: description} for the boxes of a record. Fails when a box has no element: the row would be wrong."""
    window, items = dp.node_box(tree), dp.flatten(tree)
    pool = [i for i in items if i["box"] and i["role"] in dp.INTERACTIVE]
    boxes = dp.scale_boxes([i["box"] for i in pool], window, size)
    out = {}
    for letter, box in record["boxes"].items():
        best = max(range(len(pool)), key=lambda k: dp.iou(boxes[k], box))
        assert dp.iou(boxes[best], box) > 0.9, f"{record['file_name']}: no element for {letter}"
        out[letter] = dp.describe(pool[best]["node"])
    return out


def read_trees(sources, workers=6):
    """{source: accessibility tree}. Reads only the needed row groups, and only that column."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    groups = collections.defaultdict(list)
    for s in sources:
        shard, group, row = s.rsplit("/", 2)
        groups[shard, int(group)].append((int(row), s))

    def read(job):
        (shard, group), rows = job
        split = shard.split("-")[0]
        path = f"datasets/{dp.REPO}/data/{shard}-of-{dp.N_SHARDS[split]:05d}.parquet"
        with HfFileSystem().open(path, block_size=2 ** 20) as f:
            column = pq.ParquetFile(f).read_row_group(group, columns=["accessibility"]).column(0).to_pylist()
        return {s: dp.parse_blob(column[i]) for i, s in rows}

    with ThreadPoolExecutor(workers) as pool:
        return {k: v for part in pool.map(read, groups.items()) for k, v in part.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/prepared_1280")
    p.add_argument("--split", default="val")
    a = p.parse_args()
    records = dp.load_split(a.data, a.split)
    trees = read_trees([r["source"] for r in records])
    out = Path(a.data) / a.split / "metadata_names.jsonl"
    lines = []
    for r in records:
        with Image.open(r["path"]) as img:
            names = names_for(r, trees[r["source"]], img.size)
        lines.append(json.dumps({**{k: v for k, v in r.items() if k != "path"}, "names": names}, ensure_ascii=False))
    out.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} examples in {out}")
