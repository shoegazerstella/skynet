"""Generate decision_model_v3.ipynb, the Google Colab (free T4) notebook of run 3.

    python training/build_notebook_v3.py

It takes the cells of run 2 (build_notebook_v2.py) and changes only what is listed here: training continues from the
LoRA of run 2, on many more GUIrilla examples, and the prompt also lists the names of the elements. Every change
must match the cells of run 2 exactly, or this script stops.

The notebook is one self-contained file. Generating it again after a change to an embedded file starts a new run
on Drive. License of the notebook: see build_notebook_v2.py.
"""
import json
from pathlib import Path

import build_notebook_v2 as v2

HERE = Path(__file__).resolve().parent
CELLS = v2.CELLS


def find(start):
    """Index of the only cell whose text starts with `start`."""
    hits = [i for i, (_, text) in enumerate(CELLS) if text.startswith(start)]
    assert len(hits) == 1, f"{len(hits)} cells start with {start!r}"
    return hits[0]


def cell(start, text):
    """Replace a whole cell, or remove it with None."""
    i = find(start)
    if text is None:
        del CELLS[i]
    else:
        CELLS[i] = (CELLS[i][0], text.strip("\n"))


def change(start, *pairs):
    """Replace exact pieces of a cell."""
    i = find(start)
    kind, text = CELLS[i]
    for old, new in pairs:
        assert text.count(old) == 1, f"{text.count(old)} times in the cell {start!r}: {old!r}"
        text = text.replace(old, new)
    CELLS[i] = (kind, text)


# ---------------------------------------------------------------- introduction and settings

change("# Decision model for macOS",
       ("run 2: more data", "run 3: element names and more data"),
       ("plus a task. **Output:**", "a task, and the role and name of each tagged element. **Output:**"))
i = find("# Decision model for macOS")
kind, text = CELLS[i]
start, end = text.index("- **What changed from run 1:**"), text.index("The install cell and model setup")
CELLS[i] = (kind, text[:start] + """- **What changed from run 2:** the prompt also lists the tagged elements, such as `T: button "Support"`, and there are thousands more GUIrilla examples, from many more apps. In a quarter of the training examples the list is left out, because many real controls have no name and the model must keep reading the image. Images are at most 1024 px, as in the app. Screen2AX is not used this time.
- **Before you start:** run 2 must be finished, and its folder must be on the same Google Drive. Training continues from its LoRA.
- **Time:** building the data takes a while the first time, then training takes a few hours. If Colab disconnects, press *Run all* again: a finished dataset is reused, and training resumes from the last checkpoint. The dataset needs a few GB on Drive.

""" + text[end:])

change("CFG = {",
       ('"max_side": 1280,', '"max_side": 1024,'),
       ('    "n_extra": 1000, "extra_per_screen": 10,           # Screen2AX, training only\n',
        '    "n_more": N_MORE, "more_per_app": PER_APP,           # more GUIrilla examples, training only\n'
        '    "n_gold": N_GOLD, "gold_per_app": 20,                # GUIrilla-Gold, only for the final score\n'
        '    "without_names": 0.25,                           # training examples with no list of names\n'),
       ('"start_from": "run_425ed5d8",                    # folder of run 1 on Drive',
        '"start_from": "run_2ec70642",                    # folder of run 2 on Drive'))
change("CFG = {",
       ("SAVE_STEPS = 20                      # one checkpoint every 20 optimizer steps",
        "SAVE_STEPS = 50                      # one checkpoint every 50 optimizer steps"))
SIZES = {"N_MORE": 4000, "PER_APP": 20, "N_GOLD": 500}       # about 5000 fit under this limit per app, before drawing the tags
change("CFG = {", *((k, str(v)) for k, v in SIZES.items()))
change("import os\nfrom pathlib import Path", ("if free_gb < 3:", "if free_gb < 5:"))

change("The next three cells write", ("`data_extra.py`", "`data_more.py`"))
cell("%%writefile data_extra.py", "%%writefile data_more.py\n" + (HERE / "data_more.py").read_text())
change("import gc, hashlib",
       ("import data_extra, data_prep, metrics", "import data_more, data_prep, metrics"),
       ('EXTRA_CODE = Path("data_extra.py").read_text()', 'MORE_CODE = Path("data_more.py").read_text()'),
       ('EXTRA_KEY = short_hash([DATA_KEY, CFG["n_extra"], CFG["extra_per_screen"], EXTRA_CODE])',
        'MORE_KEY = short_hash([DATA_KEY, CFG["n_more"], CFG["more_per_app"], CFG["n_gold"], CFG["gold_per_app"], MORE_CODE])'),
       ("[CFG, DATA_CODE, EXTRA_CODE]", "[CFG, DATA_CODE, MORE_CODE]"),
       ("RUN_1 = BASE", "RUN_2 = BASE"),
       ('if not (RUN_1 / "final_lora.pt")', 'if not (RUN_2 / "final_lora.pt")'),
       ("{RUN_1 / 'final_lora.pt'} not found. Finish run 1 first", "{RUN_2 / 'final_lora.pt'} not found. Finish run 2 first"),
       ("If run 1 has another", "If run 2 has another"))


# Google Drive comes first: it is the only step that needs a person.
i = find("## 1. GPU check")
CELLS[i:i] = [("markdown", """
## 0. Connect Google Drive

Run this cell first and allow the access. Then choose *Runtime > Run after*, or *Run all*: nothing else needs an answer.
""".strip("\n")), ("code", """
from pathlib import Path
from google.colab import drive

drive.mount("/content/drive")
if not Path("/content/drive/MyDrive/decision_model/run_2ec70642/final_lora.pt").exists():
    raise RuntimeError("The LoRA of run 2 is not on this Google Drive. Did you choose the right account?")
print("Google Drive is connected and the LoRA of run 2 is there. You can run all the other cells.")
""".strip("\n"))]


# ---------------------------------------------------------------- data

cell("**Extra training data.**", """
**More training data, and a better test.** The new training examples come from other rows of the same dataset, never from an app of the validation or test sets. [GUIrilla-Gold](https://huggingface.co/datasets/macpaw-research/GUIrilla-Gold) is the part of the test split that people checked by hand: it is used only for the final score. This is the longest part of the data preparation. The result is saved on Drive and reused.
""")
cell("EXTRA_DIR = Path.cwd()", '''
MORE_DIR = Path.cwd() / f"more_{MORE_KEY}"
MORE_ZIP = BASE / f"more_{MORE_KEY}.zip"

def build_more(attempts=3):
    for attempt in range(1, attempts + 1):
        tmp = new_folder(MORE_DIR.with_name(MORE_DIR.name + "_tmp"))
        try:
            gold = data_more.build_gold(tmp / "gold", CFG["n_gold"], CFG["gold_per_app"], CFG["none_fraction"], CFG["max_side"])
            data_more.build_more(tmp / "more", CFG["n_more"], train + val + test + gold, CFG["more_per_app"],
                                 CFG["none_fraction"], CFG["max_side"])
            break
        except OSError as e:                             # network trouble while streaming
            if attempt == attempts:
                raise
            print(f"Attempt {attempt} failed ({type(e).__name__}: {e}). Starting again.")
            time.sleep(15)
    partial = MORE_ZIP.with_name(MORE_ZIP.name + ".tmp")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(tmp.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(tmp))
    os.replace(partial, MORE_ZIP)
    os.replace(tmp, MORE_DIR)

if not MORE_DIR.exists() and MORE_ZIP.exists():
    try:
        tmp = new_folder(MORE_DIR.with_name(MORE_DIR.name + "_tmp"))
        with zipfile.ZipFile(MORE_ZIP) as z:
            z.extractall(tmp)
        os.replace(tmp, MORE_DIR)
        print("Reusing the data from", MORE_ZIP)
    except (zipfile.BadZipFile, OSError) as e:
        print(f"The saved data is damaged ({e}). Building it again.")
if not MORE_DIR.exists():
    build_more()

more, gold = data_prep.load_split(MORE_DIR / "more", "train"), data_prep.load_split(MORE_DIR / "gold", "test")
assert (len(more), len(gold)) == (CFG["n_more"], CFG["n_gold"]), (len(more), len(gold))
first_train = train
train = data_more.mix_names(first_train + more, CFG["without_names"], CFG["seed"])
data_prep.check({"train": train, "val": val, "test": test})
data_prep.check({"train": train, "val": val, "gold": gold})     # test and gold may share apps: both are only for scoring
print(f"Training set: {len(first_train)} + {len(more)} = {len(train)} examples, {len({r['app_name'] for r in train})} apps, "
      f"{sum(not r['names'] for r in train)} without names")
print(f"Gold: {len(gold)} examples, {len({r['app_name'] for r in gold})} apps")
print(data_prep.prompt_for(gold[0]))
data_prep.contact_sheet([r for r in more if r["answer"] != data_prep.NONE][:4]
                        + [r for r in more if r["answer"] == data_prep.NONE][:2], "preview_more.png")
display(ShowImage("preview_more.png", width=1400))
''')

change("from transformers import AutoProcessor",
       ("for r in train + val + test}", "for r in train + val + test + gold}"),
       ("longest = max(train + val + test,", "longest = max(train + val + test + gold,"))
change("model = FastVisionModel.get_peft_model(",
       ('RUN_1_LORA = torch.load(RUN_1 / "final_lora.pt"', 'RUN_2_LORA = torch.load(RUN_2 / "final_lora.pt"'),
       ("for n, w in RUN_1_LORA.items()}", "for n, w in RUN_2_LORA.items()}"),
       ('"the LoRA of run 1 does not fit this model"', '"the LoRA of run 2 does not fit this model"'),
       ('for w in RUN_1_LORA.values()), "the LoRA of run 1 is damaged"', 'for w in RUN_2_LORA.values()), "the LoRA of run 2 is damaged"'))


# ---------------------------------------------------------------- scores

cell("## 6. Test before training", """
## 6. Score of run 2

The model reads the image and the prompt once. Only the logits of the letters shown in that image, plus `0`, are compared. This scores the model of run 2 on the same examples, with the prompt it was trained with (no names). The results are saved on Drive and reused after a disconnect.
""")
i = find("AMP_DTYPE = torch.bfloat16")
kind, text = CELLS[i]
CELLS[i] = (kind, text[:text.index('before = saved_predictions(RUN_DIR / "test_before.jsonl", test)')] + '''
SETS = {"val": val, "test": test, "gold": gold}

def without_names(records):
    return [{**r, "names": None} for r in records]

def score_all(name, change=lambda records: records):
    """Predictions for the three sets, from Drive when they are already there."""
    out = {}
    for s, records in SETS.items():
        path = RUN_DIR / f"{s}_{name}.jsonl"
        out[s] = saved_predictions(path, records)
        if out[s] is None:
            out[s] = predict(change(records), f"{s}, {name}")
            save_predictions(out[s], path)
    return out

restore_lora(RUN_2_LORA)
run_2 = score_all("run2", without_names)
restore_lora(START_LORA)
assert adapter_is_zero()
display(Markdown("**Run 2, validation**\\n\\n" + metrics.report(run_2["val"])))''')

change("## 8. Overfit check", ("will not learn 1500", "will not learn thousands"))
change("## 9. Training", ("starting from the LoRA of run 1", "starting from the LoRA of run 2"),
       ("Validation accuracy is measured once at the end, only to report it. The test set is", "Test and Gold are"))
change("def start_or_resume():", ("restore_lora(RUN_1_LORA)", "restore_lora(RUN_2_LORA)"))
i = find('model.save_pretrained(str(RUN_DIR / "lora"))')
kind, text = CELLS[i]
CELLS[i] = (kind, text[:text.index("val_after = ")].rstrip())

cell("## 10. Test after training", """
## 10. Results

*Before* is run 2, without names, as it was trained. *After* is this run, with names. The examples are the same.

- **Validation** (100) is for choices, such as whether to use this model.
- **Test** (100) and **Gold** (500, checked by hand) are only for the final score. Gold comes from the same test split, so the two can share a few examples.
- The last table is this run **without** names, to see whether it still reads the image.
""")
cell('after = saved_predictions(RUN_DIR / "test_after.jsonl", test)', '''
after = score_all("after")
after_plain = score_all("after_without_names", without_names)
parts = [f"### {title}\\n\\n" + metrics.report(run_2[s], after[s]) for s, title in
         (("val", "Validation"), ("test", "Test"), ("gold", "Gold"))]
parts.append("### Gold, this run without names\\n\\n" + metrics.report(run_2["gold"], after_plain["gold"]))
report = "\\n\\n".join(parts)
write_text(RUN_DIR / "report.md", report)
display(Markdown(report))
''')
cell("**Compared with run 1.**", None)
cell("first = saved_predictions(RUN_1", None)
change("**Ten errors**", ("**Ten errors**", "**Ten validation errors**"))
change("if metrics.error_sheet(test, after,", ("error_sheet(test, after,", 'error_sheet(val, after["val"],'),
       ("No errors on the test set.", "No errors on the validation set."))


# ---------------------------------------------------------------- use on the mac

i = find("Download the folder `decision_model_merged`")
CELLS[i] = ("markdown", """
**On the Mac.** Download `adapter_model.safetensors` and `adapter_config.json` from the `lora` folder of this run into `colab_lora/run3/` of the project. Then:

```bash
source .venv/bin/activate
python training/merge_colab.py --adapter colab_lora/run3 --out decision_model_mlx_run3
python training/evaluate_model.py --model decision_model_mlx_run3 --data data/prepared --split val --names
```

---
Based on a notebook by [Unsloth](https://github.com/unslothai/notebooks), licensed LGPL-3.0. Data: GUIrilla-Task and GUIrilla-Gold by MacPaw Research, CC-BY-NC-4.0, non-commercial use only. Run 2, which this run continues, also used Screen2AX (Apache-2.0).
""".strip("\n"))


def check():
    """No name of run 2 that no longer exists may be left, and every code cell must be valid Python."""
    for kind, text in CELLS:
        for old in ("RUN_1", "EXTRA_", "data_extra", "n_extra"):
            assert old not in text, f"{old} is still in: {text[:60]!r}"
        if kind == "code" and not text.startswith("%%"):
            compile("\n".join(l for l in text.splitlines() if not l.lstrip().startswith("!")), text[:40], "exec")


if __name__ == "__main__":
    check()
    out = HERE / "decision_model_v3.ipynb"
    out.write_text(json.dumps(v2.build(), indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {out} ({len(CELLS)} cells)")
