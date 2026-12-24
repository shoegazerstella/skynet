# Training

Training runs on Google Colab: see [docs/training.md](../docs/training.md). `data_prep.py` and `metrics.py` are in [`assistant/`](../assistant), because the app uses them too.

| File | Purpose |
|---|---|
| `decision_model_v2.ipynb` | The Colab notebook, as it was used for run 2 |
| `build_notebook_v2.py` | Generates the notebook. It has no options, and running it **overwrites** the notebook |
| `data_extra.py` | Extra training examples for run 2 |
| `merge_colab.py` | Merges the adapter from Colab into the base model |
| `evaluate_model.py`, `whole_windows.py` | Accuracy, on the test set and on whole windows |
| `publish_model.py`, `model_card.md` | Uploads the model to Hugging Face, with its description |
