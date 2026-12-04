"""Chest X-ray study, version 2: better thresholds and honest error bars.

The original study used a fixed 0.5 threshold. On the test images, ResNet50
then flagged 82 of 234 normal X-rays as pneumonia. This script asks three
questions using the 624 saved test probabilities (no images are needed):

1. With 624 test images, how uncertain is each score? Bootstrap 95%
   intervals answer this.
2. Can a better threshold cut false alarms without missing many pneumonia
   cases? Picking a threshold on the same images it is scored on would be
   cheating, so the images are split in half: pick on one half, score on
   the other half, then swap. Every image is scored by a threshold that was
   chosen without it.
3. Does averaging the two trained models (regularized CNN + ResNet50) help?

Run from the repository folder:
    python v2/threshold_study.py
Results go to v2/results/.

Version 2 was written with help from an AI assistant (Claude).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
SCORES_PATH = HERE / "test_scores.csv"
RESULTS = HERE / "results"

SEED = 417               # Same seed as the original study.
BOOTSTRAP_ROUNDS = 2000  # How many resampled test sets to build for the intervals.
REPEATS = 100            # How many different half/half splits to try for question 2.
TARGET_SENSITIVITY = 0.95  # Screening rule: keep catching at least 95% of pneumonia cases.


# ---------------------------------------------------------------------------
# Basic scores
# ---------------------------------------------------------------------------


def counts_at(labels, probabilities, threshold):
    """Confusion counts when 'probability >= threshold' means pneumonia."""
    predicted = probabilities >= threshold
    tp = int(np.sum(predicted & (labels == 1)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    fp = int(np.sum(predicted & (labels == 0)))
    return tn, fp, fn, tp


def rates(tn, fp, fn, tp):
    sensitivity = tp / (tp + fn)   # Share of pneumonia images caught.
    specificity = tn / (tn + fp)   # Share of normal images correctly left alone.
    return {
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


# ---------------------------------------------------------------------------
# Question 1: bootstrap intervals
# ---------------------------------------------------------------------------


def bootstrap_intervals(labels, probabilities, threshold):
    """Resample the 624 images with replacement many times and re-score.

    The middle 95% of the resampled scores is the 95% interval. A wide
    interval means the test set is too small to pin the number down.
    """
    generator = np.random.default_rng(SEED)
    collected = {"sensitivity": [], "specificity": [], "f1": [], "roc_auc": []}
    size = len(labels)
    for _ in range(BOOTSTRAP_ROUNDS):
        pick = generator.integers(0, size, size)
        sample_labels = labels[pick]
        sample_probs = probabilities[pick]
        if len(set(sample_labels.tolist())) < 2:
            continue  # Needs both classes; almost never happens with 624 images.
        result = rates(*counts_at(sample_labels, sample_probs, threshold))
        collected["sensitivity"].append(result["sensitivity"])
        collected["specificity"].append(result["specificity"])
        collected["f1"].append(result["f1"])
        collected["roc_auc"].append(roc_auc_score(sample_labels, sample_probs))
    intervals = {}
    for name, values in collected.items():
        intervals[name] = (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))
    return intervals


# ---------------------------------------------------------------------------
# Question 2: choosing a threshold without peeking
# ---------------------------------------------------------------------------


def pick_threshold(labels, probabilities, rule):
    """Choose a threshold using only the images passed in.

    "screening": the HIGHEST threshold that still catches at least
                 TARGET_SENSITIVITY of pneumonia cases. Higher threshold means
                 fewer false alarms, so this keeps sensitivity and cuts alarms.
    "balanced":  the threshold with the best balanced accuracy (the average of
                 sensitivity and specificity), so both classes count equally.
    """
    candidates = np.unique(probabilities)  # Every distinct score is a possible cut-off.
    if rule == "screening":
        best_threshold = candidates[0]  # The lowest cut-off flags everything, so it always qualifies.
        for threshold in candidates:
            result = rates(*counts_at(labels, probabilities, threshold))
            if result["sensitivity"] >= TARGET_SENSITIVITY and threshold > best_threshold:
                best_threshold = threshold
    elif rule == "balanced":
        best_threshold = 0.5
        best_value = -1.0
        for threshold in candidates:
            result = rates(*counts_at(labels, probabilities, threshold))
            if result["balanced_accuracy"] > best_value:
                best_value = result["balanced_accuracy"]
                best_threshold = threshold
    else:
        raise ValueError(f"Unknown rule: {rule}")
    return float(best_threshold)


def cross_fit(labels, probabilities, rule, seed):
    """Split the images in half. Pick on one half, predict the other, swap.

    Returns one yes/no prediction per image, each made with a threshold that
    was chosen without seeing that image, plus the two thresholds used.
    """
    predicted = np.zeros(len(labels), dtype=bool)
    thresholds = []
    halves = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    for pick_rows, score_rows in halves.split(probabilities, labels):
        threshold = pick_threshold(labels[pick_rows], probabilities[pick_rows], rule)
        thresholds.append(threshold)
        predicted[score_rows] = probabilities[score_rows] >= threshold
    return predicted, thresholds


def counts_from_predictions(labels, predicted):
    tp = int(np.sum(predicted & (labels == 1)))
    fn = int(np.sum(~predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    fp = int(np.sum(predicted & (labels == 0)))
    return tn, fp, fn, tp


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def load_models():
    table = pd.read_csv(SCORES_PATH)
    labels = table["label"].to_numpy()
    models = {
        "Regularized CNN": table["regularized_cnn_probability"].to_numpy(),
        "ResNet50": table["resnet50_probability"].to_numpy(),
        # Question 3: a plain average of the two trained models. It has no
        # settings to tune, so nothing about it is fitted to the test images.
        "Average of both": ((table["regularized_cnn_probability"] + table["resnet50_probability"]) / 2).to_numpy(),
    }
    return labels, models


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    labels, models = load_models()
    rows = []

    for name, probabilities in models.items():
        auc = roc_auc_score(labels, probabilities)
        intervals = bootstrap_intervals(labels, probabilities, 0.5)

        # The original fixed threshold, for comparison.
        tn, fp, fn, tp = counts_at(labels, probabilities, 0.5)
        fixed = rates(tn, fp, fn, tp)
        rows.append({"model": name, "threshold_rule": "fixed 0.5", "thresholds_used": "0.5",
                     "normal_flagged": fp, "pneumonia_missed": fn, **fixed, "roc_auc": auc,
                     "sensitivity_95ci": intervals["sensitivity"], "specificity_95ci": intervals["specificity"],
                     "roc_auc_95ci": intervals["roc_auc"], "repeat_specificity_range": ""})

        for rule in ("screening", "balanced"):
            # The main result uses the study's seed ...
            predicted, thresholds = cross_fit(labels, probabilities, rule, SEED)
            tn, fp, fn, tp = counts_from_predictions(labels, predicted)
            result = rates(tn, fp, fn, tp)
            # ... and REPEATS other seeds show how much the result depends on
            # which images landed in which half.
            repeat_specificity = []
            for repeat in range(REPEATS):
                again, _ = cross_fit(labels, probabilities, rule, repeat)
                repeat_specificity.append(rates(*counts_from_predictions(labels, again))["specificity"])
            spread = (float(np.percentile(repeat_specificity, 5)), float(np.percentile(repeat_specificity, 95)))
            rows.append({"model": name, "threshold_rule": rule,
                         "thresholds_used": " / ".join(f"{t:.3f}" for t in thresholds),
                         "normal_flagged": fp, "pneumonia_missed": fn, **result, "roc_auc": auc,
                         "sensitivity_95ci": "", "specificity_95ci": "", "roc_auc_95ci": "",
                         "repeat_specificity_range": spread})
        print(f"done: {name}")

    table = pd.DataFrame(rows)
    for column in ("sensitivity_95ci", "specificity_95ci", "roc_auc_95ci", "repeat_specificity_range"):
        table[column] = table[column].apply(lambda v: f"{v[0]:.3f} to {v[1]:.3f}" if isinstance(v, tuple) else v)
    table.round(4).to_csv(RESULTS / "threshold_comparison.csv", index=False)
    print(table.round(3).drop(columns=["thresholds_used"]).to_string(index=False))
    draw_roc(labels, models)


def draw_roc(labels, models):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    colours = {"Regularized CNN": "#007E77", "ResNet50": "#225A83", "Average of both": "#A74B19"}
    for name, probabilities in models.items():
        false_alarm, caught, _ = roc_curve(labels, probabilities)
        ax.plot(false_alarm, caught, color=colours[name],
                label=f"{name} (AUC {roc_auc_score(labels, probabilities):.3f})")
        tn, fp, fn, tp = counts_at(labels, probabilities, 0.5)
        ax.plot(fp / (fp + tn), tp / (tp + fn), "o", color=colours[name])
    ax.plot([0, 1], [0, 1], ":", color="#999999")
    ax.set_xlabel("Normal images flagged (1 - specificity)")
    ax.set_ylabel("Pneumonia images caught (sensitivity)")
    ax.set_title("Every threshold at once. Dots mark the fixed 0.5 threshold.")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "roc_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
