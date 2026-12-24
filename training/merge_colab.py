"""Merge the LoRA trained on Colab into the base model, on the Mac. No GPU or PyTorch needed.

  python training/merge_colab.py --adapter colab_lora --out decision_model_mlx

`--adapter` is the `lora` folder of a run on Google Drive, or any folder with its
adapter_model.safetensors and adapter_config.json. The result works with evaluate_model.py,
assist.py --model and mlx-vlm.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant"))

PREFIX = "base_model.model."


def pairs(weights):
    """{base weight name: (A, B)} from PEFT names. Fails on anything it does not understand."""
    found = {}
    for key, w in weights.items():
        m = re.fullmatch(re.escape(PREFIX) + r"(.+)\.lora_([AB])(?:\.default)?\.weight", key)
        if not m:
            raise ValueError(f"unexpected adapter weight: {key}")
        found.setdefault(m[1] + ".weight", {})[m[2]] = w
    broken = [k for k, v in found.items() if set(v) != {"A", "B"}]
    if broken:
        raise ValueError(f"incomplete LoRA pairs: {broken[:3]}")
    return {k: (v["A"], v["B"]) for k, v in found.items()}


def scale_of(config):
    for name in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern", "modules_to_save", "fan_in_fan_out"):
        if config.get(name):
            raise ValueError(f"adapter option {name} is not supported")
    if config.get("bias", "none") != "none":
        raise ValueError("adapters with trained biases are not supported")
    return config["lora_alpha"] / config["r"]


def merge(base, lora, scale):
    """Add scale * B @ A to each base weight, in float32, and return a new dict."""
    missing = sorted(set(lora) - set(base))
    if missing:
        raise ValueError(f"{len(missing)} LoRA layers are not in the base model, for example {missing[:3]}")
    out = dict(base)
    for name, (a, b) in lora.items():
        delta = scale * (b.astype(mx.float32) @ a.astype(mx.float32))
        if delta.shape != base[name].shape:
            raise ValueError(f"{name}: LoRA shape {delta.shape}, base shape {base[name].shape}")
        if not mx.all(mx.isfinite(delta)).item():
            raise ValueError(f"{name}: NaN or infinite LoRA weights")
        out[name] = (base[name].astype(mx.float32) + delta).astype(base[name].dtype)
        mx.eval(out[name])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", default="colab_lora")
    p.add_argument("--out", default="decision_model_mlx")
    a = p.parse_args()
    files = Path(a.adapter) / "adapter_model.safetensors", Path(a.adapter) / "adapter_config.json"
    for f in files:
        if not f.exists():
            sys.exit(f"ERROR: {f} not found")
    if Path(a.out).exists():
        sys.exit(f"ERROR: {a.out} already exists. Choose another --out.")
    from huggingface_hub import snapshot_download
    from mlx_model import MODEL
    config = json.loads(files[1].read_text())
    lora = pairs(mx.load(str(files[0])))
    src = Path(snapshot_download(MODEL))
    base = {}
    for f in sorted(src.glob("*.safetensors")):
        base.update(mx.load(str(f)))
    merged = merge(base, lora, scale_of(config))
    out = Path(a.out)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file() and "safetensors" not in f.name:
            shutil.copy(f, tmp / f.name)
    mx.save_safetensors(str(tmp / "model.safetensors"), merged, metadata={"format": "pt"})
    tmp.rename(out)
    vision = sum("visual" in k for k in lora)
    print(f"Merged {len(lora)} layers ({vision} vision, {len(lora) - vision} language) into {out}")
