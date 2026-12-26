# Evaluation

This page explains how the model is scored. The scores are in [Results](results.md).

## Method

The same 100 test examples are scored before and after training. The test apps do not appear in the training data.

Run 3 is also scored on 500 examples from [GUIrilla-Gold](https://huggingface.co/datasets/macpaw-research/GUIrilla-Gold), again from apps that are not in the training data. With five times the examples, this score is less uncertain. The app gives the model the names of the controls, so its score is the one with `--names`.

For each example, the model reads the image and task with `enable_thinking=False`. We take its scores (logits) for the next token, keep only the letters shown in that image plus `0`, and apply a softmax. The highest probability is the prediction, and that probability is the confidence.

The model therefore cannot give an invalid answer. This also means the score does not show whether free text generation would return a clean single letter.

The Colab notebook scores the model before and after training. On the Mac, `evaluate_model.py` scores a merged model on the same examples. `test_after.jsonl` comes from the run folder on Drive:

```bash
python training/evaluate_model.py --model decision_model_mlx --compare test_after.jsonl
```

If you rebuild the data, old predictions no longer match the images, and the comparison stops with an error.

## Metrics

| Metric | Meaning |
|---|---|
| Accuracy, all | Share of all examples answered correctly |
| Accuracy, target tagged | Same, for the 88 examples with a letter as the answer |
| Accuracy, `0` cases | Same, for the 12 examples where the target has no tag |
| Random choice | Expected accuracy when guessing among the options shown |
| Always `0` | Accuracy of answering `0` every time: 12% |
| Coverage at 0.5 / 0.7 / 0.9 | Share of examples with at least that confidence |
| Precision at 0.5 / 0.7 / 0.9 | Accuracy on those examples only |
| Change in accuracy | After minus before, on the same examples |

Coverage and precision go together. High precision with very low coverage means the model is right only on a few easy cases.

Brackets show a 95% bootstrap interval: the examples are resampled 5,000 times to show how much the number could move with a different sample.

## Reading the results with care

- **The `0` score is very noisy.** With 12 examples, one answer moves it by about 8 points.
- **The overall score is uncertain too.** Near 50% accuracy, 100 examples give an interval of roughly plus or minus 10 points.
- **Judge training by the change in accuracy.** If its interval includes zero, the test does not show a clear improvement.
- **An interval can look falsely exact.** If every answer in a group is right, or every one is wrong, the bootstrap interval has no width. That does not mean certainty.
- **Compare both baselines.** A model that always answers `0` beats random choice here.
- **Confidence is not calibrated.** 0.9 does not mean "right 90% of the time"; the precision row shows what it means on this test.
- **Do not tune on the test set.** Use the validation split for choices, or the final score will be too optimistic.

## Error gallery

The gallery shows the 10 most confident errors, each with the image, task, right answer, given answer and confidence. A lime box marks the true target. Because it picks the most confident errors, it is not a typical sample.

Look for label problems as well as model mistakes: covered elements, unclear tasks, or two reasonable answers. See the [known data limits](data.md#known-limits).
