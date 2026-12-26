<img src="app/icon/icon.svg" width="128" alt="Skynet icon: a fox shaped like a mouse pointer">

# Skynet

A Mac app that looks at a window and clicks what you ask for, by voice or by typing. The model, the screenshots and the speech recognition all stay on your Mac.

A small vision-language model (Qwen3.5-2B, fine-tuned) sees the window with a letter on each control and answers with one letter. Skynet frames that control, asks you, and clicks it. When it does not understand, it asks what you meant, in writing and aloud.

> **It is an experiment, and it makes mistakes.** On two test sets 84% and 92% of the answers were right. It starts in test mode, which never clicks. See [Results](docs/results.md).

[![Skynet opens the browser, searches red fox on Wikipedia and calculates 7 × 6, by voice](docs/demo.gif)](docs/demo.mp4)

[Watch it with sound](docs/demo.mp4) (47 seconds). A real screen recording in one take, with a generated voice; the waits are shortened. The page shown is Wikipedia's [Red fox](https://en.wikipedia.org/wiki/Red_fox), CC BY-SA.

## Install

You need a Mac with **Apple Silicon**, **macOS 26** or later, about 7 GB of free disk space and preferably 16 GB of memory: the model uses about 5 GB.

1. Download `Skynet.zip` from the Releases page, open it and move `Skynet.app` to Applications.
2. Open it. macOS blocks it, because the app is not notarized by Apple.
3. Go to **System Settings > Privacy & Security**, scroll down and press **Open Anyway**.
4. In Skynet press **Allow…** for both permissions and turn Skynet on in System Settings, then press **Reopen Skynet**.
5. Press **Start**. The first time it downloads the model (4.5 GB) from [Hugging Face](https://huggingface.co/shoegazerstella/skynet-qwen3.5-2b).

The model is saved in `~/Library/Application Support/Skynet`. To remove everything, delete that folder and the app.

**Voice** is in English and uses Apple's on-device speech recognition: install English in **System Settings > Keyboard > Dictation**. In this mode Skynet acts without asking, unless it is unsure or the action looks risky. Move the mouse to take over. Read [how it decides](docs/assistant.md) before you use it with real clicks.

The only thing that leaves your Mac is what you ask to look up: "search the weather in Milan" opens a Google search, "search red fox on Wikipedia" opens Wikipedia, and "search jazz on Spotify" opens the search in Spotify.

## Run from source

Needs [uv](https://docs.astral.sh/uv/) and the Xcode command line tools.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest tests

python assistant/assist.py --dry-run   # in the terminal
app/build.sh --dev                     # app that uses this folder
app/build.sh                           # self-contained app, in dist/
```

## Folders

| Folder | What is in it |
|---|---|
| [`app/`](app) | The Mac app: the window (SwiftUI), the icon and `build.sh` |
| [`assistant/`](assistant) | Everything that runs on the Mac: reads the window, asks the model, clicks. This folder is copied into the app |
| [`training/`](training) | The Colab notebook, and the scripts to merge, score and publish the model |
| [`tests/`](tests) | Automatic tests |
| [`docs/`](docs) | Documentation |

`app/`, `assistant/` and `training/` each have a README with their files. Run the commands from the project folder.

## The model

Skynet does not use a ready-made model: it uses our own fine-tuned version of **Qwen3.5-2B**, an open vision-language model.

- **What it learned.** One task: look at a window with a letter on each control, read a request such as "open the search field", and answer with the letter of the right control, or `0` if none fits.
- **How.** With a LoRA: the original weights stay frozen, and training only learns a small set of extra weights, the adapter. We trained it in three runs: 500 examples from GUIrilla-Task, then those 500 again plus 1000 from Screen2AX, then 4500 from GUIrilla-Task with the name of each control in the prompt.
- **What the app downloads.** The adapter is already merged into the original weights, so it is one complete 4.5 GB model for Apple's MLX, with no separate LoRA file to load.
- **What changed.** On 100 test examples, from apps it had never seen in training, the right answers went from **40%** with the original model to **84%**. On 500 more examples it got **92%**. See [Results](docs/results.md).

## Fine-tune the model

You can repeat the training or continue with your own data. Training runs on a free Google Colab T4, in about an hour; the rest runs on the Mac.

1. **Train.** Open [`training/decision_model_v2.ipynb`](training/decision_model_v2.ipynb) in Colab, choose a T4 GPU and press **Run all**. It downloads and prepares the data, trains, scores the model before and after, and saves everything on your Google Drive.
   This notebook continues from the LoRA of our first run, which is not published, so as it is it stops at the start. [How to start from the base model](docs/training.md#start-from-the-base-model) explains the change.
2. **Merge.** Copy the `lora` folder of your run from Drive to `colab_lora/`, then merge it into the base model:

   ```bash
   python training/merge_colab.py --adapter colab_lora --out decision_model_mlx
   ```
3. **Score** it on the 100 test examples ([how to build them](docs/deployment.md#2-check-it)):

   ```bash
   python training/evaluate_model.py --model decision_model_mlx
   ```
4. **Use it.** `assist.py` and the `--dev` app use `decision_model_mlx/` when it exists. To publish it for the released app, change `REPO` and `REVISION` in `assistant/model_files.py` and run `training/publish_model.py`.

To train on your own examples, produce the same format: an image with letter tags, a task and the right letter. It is described in [Data](docs/data.md#output-format). The settings and the checks are in [Training](docs/training.md).

## Documentation

- [Assistant](docs/assistant.md): permissions, commands and safety
- [Results](docs/results.md) and [how they are measured](docs/evaluation.md)
- [Data](docs/data.md), [training](docs/training.md) and [deployment](docs/deployment.md)

## Licenses

- **Code:** [MIT](LICENSE), except the training notebooks and their generators, `training/build_notebook_v2.py` and `build_notebook_v3.py`: they are modified from an [Unsloth notebook](https://github.com/unslothai/notebooks), LGPL-3.0.
- **Model:** CC-BY-NC-4.0, **non-commercial use only**, because of the [GUIrilla-Task](https://huggingface.co/datasets/macpaw-research/GUIrilla-Task) training data. The base model is Apache-2.0.

Inspired by [Skyfall](https://github.com/PycKamil/skyfall).
