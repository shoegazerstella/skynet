import numpy as np

import metrics as m


def rec(ans, letters="ABC", name="x"):
    return {"file_name": name, "answer": ans, "letters": list(letters)}


def test_only_present_letters_count():
    ids = {"A": 0, "B": 1, "C": 2, "D": 3, "0": 4}
    p = m.predict_from_logits(np.array([0, 2.0, 0, 99, 0]), rec("B"), ids)
    assert p["prediction"] == "B" and p["n_options"] == 4
    assert abs(p["confidence"] - np.exp(2) / (np.exp(2) + 3)) < 1e-9


def test_summary_and_paired_change():
    def make(right):
        return [{"file_name": str(i), "answer": "0" if i < 2 else "A", "prediction": ("0" if i < 2 else "A") if i in right else "B",
                 "confidence": 0.95 if i in right else 0.4, "p_correct": 0, "n_options": 4} for i in range(10)]
    s = m.summarize(make({0, 2, 3}))
    assert s["all"]["accuracy"] == 0.3 and s["none"]["accuracy"] == 0.5 and s["random_baseline"] == 0.25
    assert s["thresholds"]["0.9"] == {"coverage": 0.3, "n": 3, "precision": 1.0, "ci95": [1.0, 1.0]}
    assert abs(m.paired_change(make({0}), make({0, 1, 2}))["change"] - 0.2) < 1e-9
    assert "Change in accuracy: +20.0" in m.report(make({0}), make({0, 1, 2}))
    assert m.summarize(make(set()))["thresholds"]["0.9"]["precision"] is None
