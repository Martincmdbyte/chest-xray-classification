# Chest X-ray classification, version 2: thresholds and error bars

Version 2 sits beside the original study, which is unchanged. It does not retrain anything. It re-analyses the **624 saved test probabilities** from the original run ([test_scores.csv](test_scores.csv): one label and three model probabilities per image, with no images or filenames).

Version 2 was written with help from an AI assistant (Claude). I reviewed and ran it, and the numbers below come from that run.

## The question

With the fixed 0.5 threshold, ResNet50 caught 383 of 390 pneumonia images but also flagged **82 of 234 normal images**. Validation specificity had been 93%. On test it was 65%. The models were too eager to say "pneumonia" on the test images. Is that a problem with the models, or with the threshold?

The ROC AUC of 0.95 suggests the models rank images well and the 0.5 cut-off is in the wrong place.

![ROC curves for the three models](results/roc_curves.png)

## Results

To choose a threshold without cheating, version 2 splits the 624 images in half. It picks a threshold on one half, scores the other half, then swaps. Every image is judged by a threshold that was chosen without it. Two rules were tried:

- **Screening:** the highest threshold that still catches at least 95% of pneumonia cases.
- **Balanced:** the threshold with the best balanced accuracy (sensitivity and specificity count equally).

| Model | Threshold | Normal flagged (of 234) | Pneumonia missed (of 390) | Sensitivity | Specificity | F1 |
|---|---|---:|---:|---:|---:|---:|
| ResNet50 | fixed 0.5 (original) | 82 | 7 | 0.982 | 0.650 | 0.896 |
| ResNet50 | screening | **48** | 21 | 0.946 | 0.795 | 0.914 |
| ResNet50 | balanced | 28 | 36 | 0.908 | 0.880 | 0.917 |
| Average of both | screening | 52 | 16 | 0.959 | 0.778 | 0.917 |
| Average of both | balanced | **25** | 39 | 0.900 | 0.893 | 0.916 |
| Regularized CNN | screening | 62 | 22 | 0.944 | 0.735 | 0.898 |

All rows, with 95% intervals, are in [results/threshold_comparison.csv](results/threshold_comparison.csv).

What the numbers say:

- **Moving the threshold is a trade, not a free win.** For ResNet50, the screening rule cut false alarms from 82 to 48, but missed pneumonia images went from 7 to 21. Which trade is right depends on what the tool is for. For screening, a missed case usually costs more than a false alarm.
- **The chosen thresholds were high**, between 0.90 and 0.97 for ResNet50. The models are over-confident about pneumonia on this test set. Class weights in training and the difference between the training and test folders probably both contribute.
- **Averaging the two models helped a little.** ROC AUC went from 0.950 to 0.957, and at the balanced threshold it flagged the fewest normal images (25). The gain is inside the error bars, so I wouldn't call it a clear improvement.
- **The test set is small, so the error bars are wide.** At 0.5, ResNet50's specificity of 0.650 has a 95% bootstrap interval of 0.587 to 0.711. Differences of a few points between models should not be over-read.
- **The half/half split matters a little.** Over 100 different random halvings, ResNet50's screening specificity stayed between 0.761 and 0.808 (5th to 95th percentile).

### Limits

The thresholds here are tuned on images from the test folder, even though each image is scored by a threshold picked from the *other* half. That is how you would adapt a model to a new hospital: collect a labelled sample there and set the threshold on it. It is not the same as a fresh, untouched test. The original limits still apply: filename groups are only a proxy for patients, this is a teaching dataset, and this is not a diagnostic tool.

## What changed, and why

| Change | Why it helps |
|---|---|
| Bootstrap 95% intervals (2,000 resamples) | Shows how much each score could move with a different 624 images. |
| Threshold chosen on one half, scored on the other | A better threshold, measured without letting an image grade its own threshold. |
| Two threshold rules | Makes the sensitivity vs. false-alarm trade-off visible instead of hidden inside 0.5. |
| 100 repeated half/half splits | Checks that the result doesn't depend on one lucky split. |
| Average of the two trained models | A simple ensemble with nothing to tune. |
| ROC curve figure | Shows every possible threshold at once, with the original 0.5 point marked. |

**If you retrain:** save the validation probabilities as well as the test ones. Then the threshold can be chosen on validation data, which is cleaner than the half/half method here.

## Run it

```console
python v2/threshold_study.py
```

It takes about 20 seconds and needs only the core `requirements.txt`. Results are written to `v2/results/`.
