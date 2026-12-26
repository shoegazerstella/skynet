# Training

Training runs only on Google Colab, on a free T4. The scores are in [Results](results.md).

The released model was trained in three runs. Run 1 used 500 GUIrilla examples for two epochs. Run 2 continued from its LoRA, with one pass over the same 500 plus 1000 from Screen2AX. Run 3 continued from run 2, with 4500 examples from GUIrilla and the names of the controls. The notebooks of runs 2 and 3 are kept.

## Settings of run 2

| Setting | Value |
|---|---|
| Model | `unsloth/Qwen3.5-2B` |
| Method | 16-bit LoRA, `r=16`, vision and language layers |
| Learning rate | 1e-4 |
| Epochs, train examples | 1, 1500 |
| Batch, gradient accumulation | 2, 4 (if out of memory: 1, 8) |
| Images | up to 1280 px |
| Checkpoints | Google Drive |
| Time | about 63 minutes of training |

## Run it

The notebook continues from the LoRA of run 1, which is not published. It is here to show exactly how the model was trained. To run it you need your own first run on Google Drive, in `decision_model/<run>/final_lora.pt`, with its folder name in `start_from`. Otherwise it stops at the start.

1. Open `training/decision_model_v2.ipynb` in Colab.
2. Choose **Runtime > Change runtime type > T4 GPU**.
3. Choose **Runtime > Run all**, and allow Google Drive access when asked.

After a disconnection, choose **Run all** again: training continues from the last complete checkpoint on Drive. When the main training starts, it must print `Continuing from the LoRA of` your run.

## Run 3: element names and more data

Done on 26 December 2026: 563 steps, about 93 minutes on a free T4. `decision_model_v3.ipynb` continues from the LoRA of run 2, in `decision_model/run_2ec70642/final_lora.pt` on Google Drive, for one pass over 4500 examples. Run it like run 2.

| Setting | Run 2 | Run 3 |
|---|---|---|
| Prompt | Task only | Task, and the role and name of each tagged element |
| Train examples | 500 GUIrilla, 1000 Screen2AX | 4500 GUIrilla |
| Examples per app | up to 5 | up to 5 in the first 500, up to 20 in the others |
| Images | up to 1280 px | up to 1024 px, as in the app |

- **A quarter of the training examples have no list of names.** Of the usable GUIrilla targets, 35% have no name, so the model must keep reading the image.
- **It is compared with run 2** on the same examples: validation, test and 500 from GUIrilla-Gold.
- **Generating the notebook again** after a change to an embedded file starts a new run on Drive.

## Start from the base model

Without a first run, change these cells in Colab. We have not run the notebook in this form.

1. **Settings:** set `"epochs": 2`, as in our first run.
2. **Storage:** delete the `if not (RUN_1 / "final_lora.pt").exists():` check and its error.
3. **Model:** replace the `RUN_1_LORA = torch.load(...)` line with `RUN_1_LORA = START_LORA`.
4. **Training:** in `start_or_resume`, delete the line `assert not adapter_is_zero()`.
5. **Compared with run 1:** skip this section, because there is nothing to compare with.

## Checks before the full run

1. **Tokens:** every letter and `0` must be exactly one token.
2. **Loss mask:** the unmasked tokens of a batch are printed. They must be only the answer and the end-of-turn token.
3. **Overfit test:** the model trains on 20 examples. If it cannot learn them, the run stops with an error, because something in the setup is probably broken.

## Change the notebook

`build_notebook_v2.py` generates it, with `data_prep.py`, `metrics.py` and `data_extra.py` embedded. The saved notebook is the one that was used for run 2. `data_prep.py` has changed slightly since then, for the app. If you generate the notebook again, the run folder on Drive gets a new name, so Colab starts a new run.
