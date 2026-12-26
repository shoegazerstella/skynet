# Results

The released model is run 3, on the Mac, at 1024 px and with the names of the controls, as in the app: **84 of 100** on the test set and **458 of 500 (92%)** on GUIrilla-Gold. All these apps are absent from the training data.

## Run 1: 500 GUIrilla examples (Colab, 24 December 2026)

Training took the test score from **40% to 75%**, on apps the model had never seen in training.

| Metric | Before | After |
|---|---|---|
| Accuracy, all (n=100) | 40.0% [30.0%, 50.0%] | 75.0% [67.0%, 83.0%] |
| Accuracy, target tagged (n=88) | 38.6% [28.4%, 48.9%] | 76.1% [67.0%, 84.1%] |
| Accuracy, "0" cases (n=12) | 50.0% [25.0%, 75.0%] | 66.7% [41.7%, 91.7%] |
| Confidence >= 0.5: coverage | 79.0% | 90.0% |
| Confidence >= 0.5: precision | 48.1% [36.7%, 59.5%] | 81.1% [73.3%, 88.9%] |
| Confidence >= 0.7: coverage | 51.0% | 81.0% |
| Confidence >= 0.7: precision | 56.9% [43.1%, 70.6%] | 84.0% [75.3%, 91.4%] |
| Confidence >= 0.9: coverage | 22.0% | 71.0% |
| Confidence >= 0.9: precision | 54.5% [31.8%, 72.7%] | 87.3% [78.9%, 94.4%] |

Random choice: 10.1%. Always "0": 12.0%. Brackets are 95% bootstrap intervals.
Change in accuracy: +35.0 points [+25.0, +45.0].

- **Setup:** a first notebook, no longer in the project, on a free T4. `unsloth/Qwen3.5-2B`, 16-bit LoRA (`r=16`), 500 examples, 2 epochs, 126 steps, batch 2 x 4, images up to 1280 px.
- **Time:** about 32 minutes of training. Scoring 100 examples took about 1 minute.
- **Loss:** from 0.88 at step 5 to 0.15 at step 110. The overfit check passed.
- **Validation after training:** 78% (random choice 9.6%). There is no "before" score on validation.
- **Errors:** 25 of 100. In 8 of them the model said `0` although the right element had a tag. In 4 it chose a letter although the answer was `0`. In 3 the untrained model had been right.

What this means:

- The gain is clear: its interval, +25 to +45 points, is far from zero.
- Confidence is more useful than before, but not enough to act alone. At 90% confidence or more, about 1 answer in 8 is still wrong, so a person has to watch. Hands-free mode does act alone, by choice, unless the action looks risky.
- The `0` score comes from only 12 examples and is very uncertain.

### Run 1 on the Mac

The converted model was scored on the same 100 test examples as on Colab: **74.0%** [65, 82], against 75.0% on Colab. It gave the same answer in 96 of 100 examples, at 0.61 s each.

The untrained model scored 42% on the Mac and 40% on Colab. The images have different sizes there (1024 and 1280 px), so do not compare the two directly.

## Run 2: continue with Screen2AX

Done on 24 December 2026 with `decision_model_v2.ipynb`. It started from the LoRA of run 1 and made one pass over 1500 examples: the same 500 plus 1000 from Screen2AX ([how they were prepared](data.md#extra-training-data-for-run-2)). 188 steps, about 63 minutes on a free T4.

**Accuracy did not clearly change.** Run 2 is less often very confident, and makes fewer mistakes when it is.

| Metric | Run 1 | Run 2 |
|---|---|---|
| Test accuracy, Colab (n=100) | 75% | 74% (change -1 point [-7, +5]) |
| Test accuracy, Mac (n=100) | 74% | 74% |
| Validation accuracy, Colab (n=100) | 78% | 83% (change +5 points [0, +10]) |
| Test, confidence >= 0.9: answers, wrong | 71, 9 wrong | 58, 4 wrong |
| 27 crowded windows, 1024 px: right | 16 | 16 |
| Same windows, confidence >= 0.7: answers, wrong | 21, 6 wrong | 18, 3 wrong |

- Taking the 58 most confident test answers of each run, the mistakes are almost the same (5 and 4). The gain is mostly better calibrated confidence, not better choices.
- The training loss stayed flat, at about 0.3 to 0.4. The gradient was NaN in 2 of 37 logged steps (10 and 80), with no visible damage.
- On the Mac, run 2 gives the same answer as on Colab in 97 of 100 examples, at 0.60 s each.
- **Live in Skynet, same 14 typed tasks** (7 in the Finder, 7 in Calculator, chosen by hand, test mode): run 2 was right in 11, run 1 in 7, counting "no element fits" as right when nothing fits. At 70% confidence or more, run 2 was wrong once and run 1 twice. Both chose the icon view for "switch to the gallery view", with over 90% confidence. With real clicks, run 2 did 7 x 6 = 42 in Calculator; it first proposed 9 for "press the number six" (66%), which was refused. The word "sign" in "press the times sign" asks for the full "yes", because of "sign in".

With 100 test examples, a change of a few points can be chance.

## Run 3: element names and more data

Done on 26 December 2026 with `decision_model_v3.ipynb`. It started from the LoRA of run 2 and made one pass over 4500 GUIrilla examples ([how they were prepared](data.md)). 563 steps, about 93 minutes on a free T4.

**It is clearly better on the larger test.** All scores are from the Mac, at 1024 px, on the same examples:

| | Run 2, without names | Run 2, with names (used before) | Run 3, with names |
|---|---|---|---|
| Gold, right (n=500) | 427 | 435 | **458** |
| Gold, "0" cases (n=60) | 48 | 33 | **55** |
| Gold, confidence >= 0.7: answers, wrong | 425, 26 wrong | 425, 25 wrong | 456, 25 wrong |
| Gold, confidence >= 0.9: answers, wrong | 361, 13 wrong | 353, 10 wrong | 418, 11 wrong |
| Test, right (n=100) | 72 | 80 | **84** |
| Test, confidence >= 0.7: answers, wrong | 71, 11 wrong | 78, 8 wrong | 86, 7 wrong |
| Validation, right (n=100) | 80 | 81 | **84** |

- **Change against run 2 with names:** +4.6 points [+2.0, +7.4] on Gold, +4 points [-1, +10] on test. The second one alone could be chance.
- **It answers more often with confidence, with about as many mistakes:** on Gold, 456 answers at 70% or more instead of 425, with 25 wrong in both cases.
- **It is much better at saying that no tagged control fits.** With names, run 2 had become worse at this.
- **On validation it was wrong more often at 70% confidence or more:** 11 of 93, against 9 of 82 for run 2 with names. The larger tests do not show this.
- **Without names,** run 3 gets 80 on test and 81 on validation.
- Colab closed the session after the training, so its final report is missing. The scores above come from `evaluate_model.py`.
- Not checked yet: the whole windows below and the same live tasks as run 2.

## Speed and live tests on the Mac

On 27 crowded windows from validation apps (25 to 47 elements, all of them candidates; `whole_windows.py`), one run each:

| Version | Right | Right at 70% confidence or more | Rounds | Seconds |
|---|---|---|---|---|
| First version, 1280 px | 18 of 27 | 16 of 20 | 4.1 | 3.6 |
| Fuller rounds, 1280 px | 16 of 27 | 15 of 21 | 2.3 | 1.5 |
| Fuller rounds, 1024 px (now used) | 16 of 27 | 15 of 21 | 2.3 | 1.2 |

The sample is too small to tell 16 from 18. Other number formats (float16, 8 bit) were not faster. On the 100 test examples at 1024 px, answers at 70% confidence or more were right 85.9% of the time.

Live, checked on the real windows: Finder new window, open Downloads, open Documents, scroll, show as icons, go back, minimize; Safari web search and scroll. Moving the mouse stopped it. Not yet checked live: clicks inside web pages, tabs, closing an app, confirming a risky action.

## Element names in the prompt

The assistant also gives the model the role and name of each tagged element, such as `T: button "Support"`. Run 2 was not trained with this list; run 3 was. Run 2 on the 100 validation examples, on the Mac (26 December 2026):

| | Without names | With names | Change |
|---|---|---|---|
| Right, 1280 px | 82 | 84 | +2 [-3, +7] |
| Right, 1024 px (used by the app) | 80 | 81 | +1 [-5, +7] |
| Confidence >= 0.7, 1024 px: answers, wrong | 82, 7 wrong | 82, 9 wrong | |

**No clear gain without new training.** At 1280 px, the right answers went from 50 to 54 of the 60 targets with a name, and from 22 to 21 of the 28 without one. The list adds about 0.03 s per look.

## Version 1.1.0 against 1.0.0

Same model, different choices around it: names and visible text come first, and it asks when it does not understand. 15 phrases on two windows drawn to look like a Spotify playlist and its search results, with the real model (25 December 2026):

| | 1.0.0 | 1.1.0 |
|---|---|---|
| Right | 6 | 13 |
| Wrong control chosen | 4 | 1 |
| Asked, with the right choice offered | - | 1 |
| Nothing found or ignored | 5 | 0 |

Some of these phrases had failed live and guided the changes, so expect a smaller gain on others. Playing a song by its title was not checked in the real Spotify before the release. Adding the app's name or the previous request to the model's prompt changed nothing: 82 of 100 on validation in all three cases.
