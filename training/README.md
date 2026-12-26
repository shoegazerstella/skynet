# Training

Training runs on Google Colab: see [docs/training.md](../docs/training.md). `data_prep.py` and `metrics.py` are in [`assistant/`](../assistant), because the app uses them too.

| File | Purpose |
|---|---|
| `decision_model_v2.ipynb` | The Colab notebook, as it was used for run 2 |
| `build_notebook_v2.py` | Generates the notebook. It has no options, and running it **overwrites** the notebook |
| `decision_model_v3.ipynb` | The Colab notebook for run 3: element names in the prompt and more GUIrilla data |
| `build_notebook_v3.py` | Generates it from the cells of run 2 |
| `data_extra.py` | Extra training examples for run 2 |
| `data_more.py` | More training examples and the Gold test set for run 3 |
| `add_names.py` | Adds the names of the elements to prepared examples |
| `merge_colab.py` | Merges the adapter from Colab into the base model |
| `evaluate_model.py`, `whole_windows.py` | Accuracy, on the test set and on whole windows |
| `publish_model.py`, `model_card.md` | Uploads the model to Hugging Face, with its description |
