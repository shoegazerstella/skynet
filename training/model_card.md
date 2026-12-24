---
license: cc-by-nc-4.0
library_name: mlx
pipeline_tag: image-text-to-text
base_model: unsloth/Qwen3.5-2B
language: en
datasets:
- macpaw-research/GUIrilla-Task
- macpaw-research/Screen2AX-Task
- macpaw-research/Screen2AX-Tree
tags:
- mlx
- macos
- gui
---

# Skynet decision model (Qwen3.5-2B)

Picks the right control in a macOS window. The input is a window screenshot with letter tags (A-X) on its controls, plus a task in English. The output is one letter, or `0` when no tagged control fits. It is the model behind the Skynet app, which downloads it at the first start.

**Non-commercial use only.** Part of the training data, GUIrilla-Task, is CC-BY-NC-4.0. The base model, Qwen3.5-2B, is Apache-2.0: its license is in `LICENSE`.

## Training

A 16-bit LoRA (`r=16`) trained on a free Colab T4 and merged into the base weights (bfloat16, 4.5 GB):

1. 500 examples from GUIrilla-Task, two epochs.
2. One more pass over those 500 plus 1000 from Screen2AX.

## Results

100 test examples, from apps that are not in the training data:

| | Accuracy |
|---|---|
| Base model (Colab) | 40% |
| This model (Colab and MacBook Air M5) | 74%, 95% interval 65-82% |
| Random choice | 10% |

At 70% confidence or more it answered 74 of the 100, and 84% of those were right. About 0.6 s per image on a MacBook Air M5, with a memory peak of about 5 GB.

## Limits

- About one answer in four is wrong. Confirm important actions yourself.
- It needs the letter tags and the exact prompt used in training: `data_prep.py` in the project makes both. General chat was not tested.
- English tasks, one left click at a time. Icons without a text label are harder.

## Data and credits

Base model by the Qwen team, in the version by Unsloth. Data by MacPaw Research: GUIrilla-Task (CC-BY-NC-4.0), Screen2AX-Task and Screen2AX-Tree (Apache-2.0).
