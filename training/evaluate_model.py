"""Score a merged model on the test or validation set, and optionally compare it with saved Colab predictions.

  python training/evaluate_model.py --model decision_model_mlx --data data/prepared_1280 --compare test_after.jsonl
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assistant"))
import metrics
from data_prep import load_split

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="data/prepared_1280")
    p.add_argument("--split", default="test", choices=["val", "test"], help="make choices on val, not on test")
    p.add_argument("--names", action="store_true", help="also list the elements in the prompt (see add_names.py)")
    p.add_argument("--compare", help="predictions of the same test set, from Colab")
    p.add_argument("--out", default="outputs/mac_test.jsonl")
    p.add_argument("--limit", type=int, help="only the first examples, for a quick check")
    a = p.parse_args()
    added = Path(a.data) / a.split / "metadata_names.jsonl"        # builds made before the names were in metadata.jsonl
    records = load_split(a.data, a.split, added.name if a.names and added.exists() else "metadata.jsonl")[:a.limit]
    if a.names and not all(r.get("names") for r in records):
        raise SystemExit("ERROR: these examples have no names. Run add_names.py first.")
    if not a.names:
        records = [{**r, "names": None} for r in records]
    other = metrics.load_predictions(a.compare)[:a.limit] if a.compare else None
    if other:
        same = [(r["file_name"], r["answer"]) for r in records] == [(o["file_name"], o["answer"]) for o in other]
        assert same, "the saved predictions belong to another test set"
    from mlx_model import DecisionModel, Guard, predict
    guard = Guard()
    dm = DecisionModel(a.model)
    start = time.time()
    preds = predict(dm, records, progress=25)
    guard.check()
    metrics.save_predictions(preds, a.out)
    print(f"{(time.time() - start) / len(records):.2f} s per example")
    print(metrics.report(preds))
    if other:
        agree = sum(x["prediction"] == y["prediction"] for x, y in zip(preds, other))
        gap = sum(abs(x["confidence"] - y["confidence"]) for x, y in zip(preds, other)) / len(preds)
        print(f"\nColab accuracy on the same examples: {metrics.summarize(other)['all']['accuracy']:.1%}")
        print(f"Same answer as Colab: {agree}/{len(preds)}. Mean confidence difference: {gap:.3f}")
