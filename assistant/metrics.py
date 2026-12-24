"""Metrics shared by the local (MLX) and Colab (Unsloth) versions. Needs only numpy and PIL."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from data_prep import NONE, load_font

THRESHOLDS = (0.5, 0.7, 0.9)


def predict_from_logits(logits, record, token_ids):
    """Softmax over the letters shown in this image plus "0". `logits`: 1-D, full vocabulary."""
    options = list(record["letters"]) + [NONE]
    z = np.asarray([float(logits[token_ids[o]]) for o in options], dtype=np.float64)
    p = np.exp(z - z.max())
    p /= p.sum()
    best = int(p.argmax())
    return {"file_name": record["file_name"], "answer": record["answer"], "prediction": options[best],
            "confidence": float(p[best]), "p_correct": float(p[options.index(record["answer"])]),
            "n_options": len(options)}


def bootstrap(values, n=5000, seed=0):
    """95% percentile interval of the mean."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return None
    means = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return [float(np.quantile(means, q)) for q in (0.025, 0.975)]


def summarize(preds):
    ok = np.array([p["prediction"] == p["answer"] for p in preds], dtype=float)
    none = np.array([p["answer"] == NONE for p in preds])
    conf = np.array([p["confidence"] for p in preds])

    def part(mask):
        n = int(mask.sum())
        return {"n": n, "accuracy": float(ok[mask].mean()) if n else None, "ci95": bootstrap(ok[mask])}

    out = {"all": part(np.ones(len(ok), bool)), "with_target": part(~none), "none": part(none),
           "random_baseline": float(np.mean([1 / p["n_options"] for p in preds])),
           "always_none_baseline": float(none.mean()), "thresholds": {}}
    for t in THRESHOLDS:
        m = conf >= t
        r = part(m)
        out["thresholds"][str(t)] = {"coverage": float(m.mean()), "n": r["n"],
                                     "precision": r["accuracy"], "ci95": r["ci95"]}
    return out


def paired_change(before, after):
    """Accuracy change on the same examples, with a paired bootstrap interval."""
    b = {p["file_name"]: p["prediction"] == p["answer"] for p in before}
    a = {p["file_name"]: p["prediction"] == p["answer"] for p in after}
    assert b.keys() == a.keys(), "before and after must use the same examples"
    d = [float(a[k]) - float(b[k]) for k in b]
    return {"change": float(np.mean(d)), "ci95": bootstrap(d)}


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _cell(r, key="accuracy"):
    ci = r["ci95"]
    return _pct(r[key]) + (f" [{_pct(ci[0])}, {_pct(ci[1])}]" if ci else "")


def report(before, after=None):
    """Markdown table for one or two prediction lists."""
    runs = [("Before", summarize(before))] + ([("After", summarize(after))] if after else [])
    s0 = runs[0][1]
    lines = ["| Metric | " + " | ".join(n for n, _ in runs) + " |", "|---|" + "---|" * len(runs)]
    for key, name in (("all", "Accuracy, all"), ("with_target", "Accuracy, target tagged"),
                      ("none", 'Accuracy, "0" cases')):
        lines.append(f"| {name} (n={s0[key]['n']}) | " + " | ".join(_cell(s[key]) for _, s in runs) + " |")
    for t in map(str, THRESHOLDS):
        lines.append(f"| Confidence >= {t}: coverage | " + " | ".join(_pct(s["thresholds"][t]["coverage"]) for _, s in runs) + " |")
        lines.append(f"| Confidence >= {t}: precision | " + " | ".join(_cell(s["thresholds"][t], "precision") for _, s in runs) + " |")
    lines += ["", f"Random choice: {_pct(s0['random_baseline'])}. Always \"0\": {_pct(s0['always_none_baseline'])}. "
              "Brackets are 95% bootstrap intervals."]
    if after:
        c = paired_change(before, after)
        lines.append(f"Change in accuracy: {100 * c['change']:+.1f} points "
                     f"[{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}].")
    return "\n".join(lines)


def error_sheet(records, preds, path, n=10, cols=2, cell=(900, 720)):
    """PNG with the n most confident errors: image, right answer, given answer, confidence.
    The right element is boxed in lime. Returns None when there are no errors."""
    by_name = {r["file_name"]: r for r in records}
    wrong = sorted((p for p in preds if p["prediction"] != p["answer"]), key=lambda p: -p["confidence"])[:n]
    if not wrong:
        return None
    rows = (len(wrong) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell[0], rows * cell[1]), "white")
    d, font = ImageDraw.Draw(sheet), load_font(18)
    for i, p in enumerate(wrong):
        r = by_name[p["file_name"]]
        x, y = (i % cols) * cell[0] + 10, (i // cols) * cell[1] + 8
        img = Image.open(r["path"]).convert("RGB")
        b = r["target_box"]
        ImageDraw.Draw(img).rectangle([b[0] - 4, b[1] - 4, b[2] + 4, b[3] + 4], outline="lime", width=3)
        img.thumbnail((cell[0] - 20, cell[1] - 80), Image.LANCZOS)
        d.text((x, y), textwrap.shorten(r["task"], 80), font=font, fill="black")
        d.text((x, y + 24), f"right: {p['answer']}   given: {p['prediction']}   confidence: {p['confidence']:.2f}",
               font=font, fill="#c4001a")
        sheet.paste(img, (x, y + 54))
    sheet.save(path)
    return sheet


def save_predictions(preds, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(json.dumps(p) for p in preds) + "\n")


def load_predictions(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l]
