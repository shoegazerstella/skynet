"""Data for run 3: many more GUIrilla training examples, and a larger test set checked by people.

  build_more()   new training examples, never from a row already used or from an app of the validation or test sets
  build_gold()   test examples from GUIrilla-Gold, the manually annotated part of GUIrilla-Task's test split
  mix_names()    leaves the list of names out of part of the examples, so the model keeps reading the image

Both sources are CC-BY-NC-4.0: non-commercial use only.
"""
from __future__ import annotations

import random

import data_prep as dp

GOLD = {"repo": "macpaw-research/GUIrilla-Gold", "n_shards": 4, "label": "gold"}


def build_more(out_dir, n, used, per_app, none_fraction=0.12, max_side=1024, seed=3408, rows_fn=dp.stream_rows, **kw):
    """`n` training examples. `used` are the records of the other sets: their rows are never used again, and
    neither are the apps of those that are not for training."""
    rows_used = {r["source"] for r in used}
    held_apps = {r["app_name"] for r in used if not r["source"].startswith("train-") or dp.app_side(r["app_name"]) == "val"}

    def rows(split, seed):
        if split != "train":
            return
        for row in rows_fn("train", seed=seed):
            if row["source"] not in rows_used and row["app_name"] not in held_apps and dp.app_side(row["app_name"]) == "train":
                yield row
    return dp.build(out_dir, n, 0, 0, none_fraction, max_side, per_app, seed, rows, **kw)["train"]


def build_gold(out_dir, n, per_app=20, none_fraction=0.12, max_side=1024, seed=3409, rows_fn=dp.stream_rows, **kw):
    """`n` test examples from GUIrilla-Gold."""
    def rows(split, seed):
        if split == "test":
            yield from rows_fn("train", seed=seed, **GOLD)      # Gold calls its only split "train"
    return dp.build(out_dir, 0, 0, n, none_fraction, max_side, per_app, seed, rows, **kw)["test"]


def mix_names(records, without, seed=3407):
    """The same examples, with no names in a fraction `without` of them."""
    rng = random.Random(f"{seed}names")
    flags = dp.none_flags(len(records), without, rng)
    return [{**r, "names": None if bare else r["names"]} for r, bare in zip(records, flags)]
