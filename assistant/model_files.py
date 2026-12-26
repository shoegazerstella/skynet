"""Finds the trained model, and downloads it from Hugging Face the first time.

Order: SKYNET_MODEL, then decision_model_mlx/ in the project folder, then the folder of the app in Application Support.
Each model has its own tag on Hugging Face and its own folder, so an update of the app also brings the new model.
Nothing about the user or the screen is sent: this only downloads public files.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
from pathlib import Path

REPO = "shoegazerstella/skynet-qwen3.5-2b"
REVISION = "run3"          # a tag on Hugging Face. Change it, and publish with it, for every new model
PROJECT = Path(__file__).resolve().parents[1]
SUPPORT = Path.home() / "Library" / "Application Support" / "Skynet"
FILES = ["*.json", "*.jinja", "*.safetensors", "merges.txt", "LICENSE", "README.md"]      # never code
NEEDED = ("config.json", "model.safetensors", "tokenizer.json")


class ModelError(RuntimeError):
    pass


def complete(folder):
    return all((Path(folder) / name).exists() for name in NEEDED)


def asks_for_code(folder):
    """True if a configuration file names Python code that the model library would run."""
    return any(key in json.loads(f.read_text()) for f in Path(folder).glob("*config.json") for key in ("model_file", "auto_map"))


def size_of(folder):
    total = 0
    for f in Path(folder).rglob("*"):
        try:
            total += f.stat().st_size if f.is_file() else 0
        except OSError:                              # finished and renamed meanwhile
            pass
    return total


def find():
    """The folder of a complete model on this Mac, or None."""
    chosen = os.environ.get("SKYNET_MODEL")
    if chosen:
        if not complete(chosen):
            raise ModelError(f"No complete model in {chosen}")
        return Path(chosen)
    return next((f for f in (PROJECT / "decision_model_mlx", SUPPORT / f"model-{REVISION}") if complete(f)), None)


def older():
    """Complete models that an earlier version of the app downloaded."""
    return [f for f in sorted(SUPPORT.glob("model*")) if f.is_dir() and f.name != f"model-{REVISION}"
            and not f.name.endswith(".partial") and complete(f)]


def ensure(log=print):
    """The model of this version, downloaded if needed. Without a connection an older one still works."""
    found = find()
    if found:
        return found
    old = older()
    try:
        new = download(SUPPORT / f"model-{REVISION}", log)
    except ModelError as e:
        if not old:
            raise
        log(f"{e} Meanwhile Skynet uses the model it already has.")
        return old[-1]
    for folder in old:                               # 4.5 GB each, and only this app uses them
        shutil.rmtree(folder, ignore_errors=True)
    return new


def download(folder, log=print, repo=None, every=1.0):
    """Download into a temporary folder and rename it at the end. Called again, it continues where it stopped."""
    repo = repo or REPO
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import HfApi, logging, snapshot_download
    logging.set_verbosity_error()
    partial = folder.with_name(folder.name + ".partial")
    partial.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    try:
        # token=False: the model is public, and a wrong token saved on the Mac would make the download fail
        info = HfApi().model_info(repo, revision=REVISION, files_metadata=True, token=False)
        total = sum(f.size or 0 for f in info.siblings)
        missing = total - size_of(partial)
        if shutil.disk_usage(partial).free < missing + 1e9:
            raise ModelError(f"Not enough free disk space: the model needs {missing / 1e9 + 1:.0f} GB.")
        log(f"Downloading the model, {total / 1e9:.1f} GB. This happens only once.")

        def progress():
            while not stop.wait(every):
                log(f"Download: {min(99, 100 * size_of(partial) // max(1, total))}%")
        threading.Thread(target=progress, daemon=True).start()
        snapshot_download(repo, revision=info.sha, local_dir=partial, allow_patterns=FILES, token=False)
    except ModelError:
        raise
    except Exception as e:                           # network, server or disk: all have the same remedy
        raise ModelError(f"Could not download the model ({type(e).__name__}). Check the connection and press Start "
                         "again: it continues from where it stopped.") from e
    finally:
        stop.set()
    if not complete(partial):
        raise ModelError(f"The model on Hugging Face ({repo}) is incomplete.")
    if asks_for_code(partial):
        raise ModelError(f"The model on Hugging Face ({repo}) asks to run code, so it was not used.")
    shutil.rmtree(partial / ".cache", ignore_errors=True)
    partial.rename(folder)
    log("Download: 100%")
    return folder
