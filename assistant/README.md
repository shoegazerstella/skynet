# Assistant

How it behaves, and its safety rules: [docs/assistant.md](../docs/assistant.md).

| File | Purpose |
|---|---|
| `assist.py` | Start here: chooses an element, frames it, asks, then clicks |
| `hands_free.py`, `panel.py` | Voice mode and its panel above the Dock |
| `mac_ui.py` | Reads, photographs and clicks windows |
| `menus.py`, `actions.py`, `open_app.py`, `web_search.py` | Menu commands, scrolling, folders, apps and web searches |
| `voice.py`, `listen.swift` | On-device speech to text |
| `mlx_model.py`, `model_files.py` | Runs the model; finds or downloads it |
| `data_prep.py`, `metrics.py` | Letter tags, prompt and reading the answer. Training uses the same two files, so the model sees the same kind of image in both places |
