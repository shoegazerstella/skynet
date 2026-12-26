# Data

## Source

[macpaw-research/GUIrilla-Task](https://huggingface.co/datasets/macpaw-research/GUIrilla-Task), licensed CC-BY-NC-4.0: non-commercial use only. Do not redistribute the prepared data commercially.

The full dataset is about 47 GB. `data_prep.py` reads small row groups from many shards over HTTP, and only these columns: `app_name`, `task`, `action`, `image_cropped`, `accessibility`, `element_data`. It never downloads the full-screen `image` column.

## Build it

```bash
python assistant/data_prep.py
```

| Option | Default | Meaning |
|---|---|---|
| `--out` | `data/prepared` | Output folder |
| `--max-side` | `1024` | Longest image side in pixels; images are never enlarged |
| `--train`, `--val`, `--test` | `500`, `100`, `100` | Examples per split |

The first real build read 2,800 rows in about 5 minutes. Time depends on the connection. See `stats.json` for the current build.

The output folder is not cleared first. Use a new folder when you change the split sizes, or old images may remain. `metadata.jsonl` is always the correct list of examples.

## Quirks in the raw rows

- `element_data` is sometimes JSON and sometimes a Python dict written as text.
- An element may have no `id`.
- `bbox` may be an empty string. The box then comes from `position` (`"x;y"`) and `size` (`"w;h"`).
- Boxes are relative to the window and measured in points. Retina images have twice as many pixels, so boxes are scaled by image size divided by window size.
- The click in `action` is absolute in some rows and window-relative in others. Both readings are accepted.

## Which rows are kept

A row is used only if all of these hold:

- The action starts with `left click`, and the task is not empty.
- The target is found by `id`, or by role and box when the `id` does not match, and the match is not ambiguous.
- The target has an interactive role, is mostly visible, is not covered by a known sheet, popover, dialog or menu, and is not tiny or larger than 40% of the window.
- The recorded click falls on the target.
- No other candidate has the same label as the target.
- At least three other candidates remain.
- The same task in the same app has not been seen with a different target.
- The app has fewer than five examples already.
- The tags fit without crowding each other or covering too much text.

Skipped rows are counted by reason in `data/prepared/stats.json`. The counts do not add up to `rows_read`: accepted rows and some rows that were not needed (for example, when a split was already full) are not listed.

## Tags

- Candidates are visible interactive elements. Overlapping duplicates are removed, and anything that overlaps the target is dropped.
- Each image has the target plus up to 23 others, or up to 24 others in a `0` example.
- Letters are drawn at random from A-X for every example, so position gives no hint.
- Each element gets a thin outline, with its letter in a small box outside it. The code picks the spot that hides the least text and detail.
- The training prompt contains the task and general instructions only. In runs 1 and 2 it had no element names or roles, so the model had to read the image. Run 3 added them.

## Element names

`training/add_names.py` adds the role and name of each tagged element to a finished build, as `names` in `metadata_names.jsonl`. It reads them from the original rows; the images do not change. With this field the prompt also lists the elements. Run 1 and run 2 were trained without it.

```bash
python training/add_names.py --data data/prepared_1280 --split val
python training/evaluate_model.py --model decision_model_mlx --split val --names
```

## `0` examples

In 12% of examples the target is left untagged and the right answer is `0`. This is done only when the target has a readable label and no remaining candidate has a similar one. The tags must also leave the untagged target fully visible.

## Splits

| Split | Examples | With answer `0` | Source |
|---|---|---|---|
| train | 500 | 60 | Dataset's train split |
| val | 100 | 12 | Dataset's train split, different apps |
| test | 100 | 12 | Dataset's test split |

An app always lands on the same side of the train/val divide. The build fails if any app appears in two splits.

## Output format

Each split folder has PNG files and a `metadata.jsonl` with one record per image:

| Field | Meaning |
|---|---|
| `file_name`, `task` | Image name and task text |
| `answer` | Correct letter, or `0` |
| `letters` | Letters shown in the image |
| `boxes` | Letter to `[x0, y0, x1, y1]`, in image pixels |
| `target_box` | True target, also present for `0` examples |
| `app_name`, `source` | App identifier and original row |

`answer`, `boxes` and `target_box` are for scoring and debugging. Never give them to the model.

## Known limits

- **Hidden elements can be tagged.** Some overlays are missing from the accessibility tree, so elements behind them look visible to the code. This was seen in preview images from the first build.
- **Some source labels look doubtful.** One test example asks to close a window, but the recorded target looks like a share or export icon.
- **`0` could still have weak hints.** At least one distractor, and usually 10-40% of them, is left untagged in every example, so an untagged control does not reveal `0`. Other visual hints cannot be ruled out.
- **Close and dismiss tasks are filtered.** Title-bar buttons can also do tasks such as "Close the window", so ambiguous rows are skipped and such tasks are never used as `0` cases when those buttons are among the candidates.
- **Colors repeat.** There are 8 colors and up to 24 tags, so color alone does not always link a tag to its element.
- **Checks depend on labels.** If the accessibility tree has poor labels, two equivalent elements may not be recognized as such.
- **Repeated tasks are checked only among the rows read.** A conflict in a row that was never read goes unnoticed.
- **Tags can still cover some detail.** Always look at `preview.png` after a build.
- **The sample is small and filtered.** Results describe clean, left-click cases, not macOS use in general.

## More data for run 3

`data_more.py` adds two sets, in the same format, with `names` in `metadata.jsonl`:

- **4000 training examples** from other rows of GUIrilla's train split, at most 20 per app. Rows already used and apps of the validation and test sets are left out. In a scan of the whole split on 26 December 2026, 9548 distinct examples from 614 training apps passed the checks of the rows, but a few apps have hundreds of them.
- **500 test examples** from [GUIrilla-Gold](https://huggingface.co/datasets/macpaw-research/GUIrilla-Gold) (CC-BY-NC-4.0), the manually annotated part of GUIrilla's test split. None of its apps is in the train split. Use it only for the final score.

## Extra training data for run 2

`data_extra.py` adds 1000 training examples from MacPaw's [Screen2AX-Task](https://huggingface.co/datasets/macpaw-research/Screen2AX-Task) (short commands and target boxes) and [Screen2AX-Tree](https://huggingface.co/datasets/macpaw-research/Screen2AX-Tree) (accessibility trees), both Apache-2.0. The 500 GUIrilla training examples, validation and test stay the same, so run 1 and run 2 can be compared. Run 2 continues from the LoRA of run 1, for one pass over all 1500 examples. The mixed model stays non-commercial because of GUIrilla.

- **Matching.** The two sources are joined by comparing screenshots. Target boxes often cover only the icon or text inside a control, so a box inside a control up to 12 times larger is accepted. Screens where fewer than 60% of the boxes fall on an element are dropped, because the tree describes another state of the window.
- **Keeping the test unseen.** Dropped: screens that look like a validation or test screen, windows whose title shares a word with a held-out bundle id (this removed Anki, which is in the held-out apps), and windows that contain a rare word from one. Some windows have no title, so an overlap that this check cannot see is still possible.
- **Result.** 1000 examples from 209 screenshots, at most 7 per screenshot, 120 with answer `0`.
- **Limits.** Far fewer screens than examples, some interfaces in Ukrainian, and some vague commands that could fit two elements.
