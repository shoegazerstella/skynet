# Deployment

From the Colab adapter to the app on other Macs.

## 1. Merge the LoRA

Copy `adapter_model.safetensors` and `adapter_config.json` from the `lora` folder of the run on Drive into `colab_lora/`, then:

```bash
source .venv/bin/activate
python training/merge_colab.py --adapter colab_lora --out decision_model_mlx
```

This merges the vision and language layers in float32, and stops if a layer does not match the base model. The result works with MLX as it is: 4.5 GB in bfloat16.

## 2. Check it

Build the test set that Colab used, once, then score the model and compare it with the answers in `test_after.jsonl`, which the notebook saves in the run folder on Drive:

```bash
PYTHONPATH=assistant python -c "import data_prep as d; d.build('data/prepared_1280', 500, 100, 100, none_fraction=0.12, max_side=1280, seed=3407)"
python training/evaluate_model.py --model decision_model_mlx --compare test_after.jsonl
```

Small differences can come from rounding. If the score falls back to the untrained level, the LoRA was probably not merged.

## 3. Publish the model

```bash
hf auth login
python training/publish_model.py --public
```

First set a new `REVISION` in `assistant/model_files.py`: every model has its own tag, and the app downloads a model again when the tag changes. The command uploads the model and `model_card.md` to the repository named there, and adds the tag. The app downloads without an account, so the repository must be public. Without `--public` a new repository stays private.

## 4. Build and release the app

```bash
app/build.sh
```

This writes `dist/Skynet.app` and `dist/Skynet.zip` (about 270 MB), with Python and every library inside. Attach the zip and its `.sha256` to a GitHub release.

The app has only a local signature, not one from an Apple developer account:

- On other Macs people must press **Open Anyway** once, as explained in the [README](../README.md).
- After each update they must press **Allow…** again: macOS ties the permissions to the exact build. The button removes the entry of the old build first.
