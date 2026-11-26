"""Compare the three models using saved confusion counts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from portfolio_style import plt, save_plot, setup_plot, write_json

HERE = Path(__file__).resolve().parent
MODELS = ("simple_cnn", "regularized_cnn", "resnet50")
DISPLAY = {"simple_cnn": "Simple CNN", "regularized_cnn": "Regularized CNN", "resnet50": "ResNet50"}

OUTPUT_FOLDER = Path("outputs/chest_xray")

def score(labels, probabilities):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=float)
    if labels.ndim != 1 or probabilities.shape != labels.shape or set(labels.tolist()) != {0, 1}:
        raise ValueError("Expected one probability per binary label, with both classes present.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be finite and within [0, 1].")
    # Use the same threshold for each model so the error counts are comparable.
    predicted_pneumonia = probabilities >= 0.5
    matrix = confusion_matrix(labels, predicted_pneumonia, labels=[0, 1])
    result = from_counts(matrix.tolist())
    result["roc_auc"] = float(roc_auc_score(labels, probabilities))
    return result


def from_counts(matrix):
    # Rows are actual labels; columns are model predictions.
    (tn, fp), (fn, tp) = matrix
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tn + tp) / (tn + fp + fn + tp),
        "positive_recall": recall,
        "specificity": specificity,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "balanced_accuracy": (recall + specificity) / 2,
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


def draw(results, path):
    setup_plot()
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.7))
    for ax, (name, values) in zip(axes, results.items()):
        matrix = np.array([[values["tn"], values["fp"]], [values["fn"], values["tp"]]])
        row_rates = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(row_rates, vmin=0, vmax=1, cmap="Blues")
        for (y, x), v in np.ndenumerate(matrix):
            ax.text(x, y, str(v), ha="center", va="center", fontsize=16, fontweight="bold",
                    color="white" if row_rates[y, x] > 0.57 else "#172A33")
        ax.set(title=DISPLAY[name], xlabel="Predicted", xticks=[0, 1], yticks=[0, 1],
               xticklabels=["Normal", "Pneumonia"], yticklabels=["Normal", "Pneumonia"])
        ax.tick_params(length=0)
    axes[0].set_ylabel("Actual dataset label")
    fig.suptitle("How each model classified the same 624 images", fontsize=15, fontweight="bold")
    fig.text(.5, .012, "Numbers are counts. Darker cells are larger fractions of their actual class.",
             ha="center", color="#46565E", fontsize=9)
    fig.tight_layout(rect=[0, 0.06, 1, 0.92])
    save_plot(fig, path)

def run(out):
    out = Path(out)
    archive = HERE / "results" / "recorded_comparison.json"
    saved = json.loads(archive.read_text(encoding="utf-8"))
    validation = saved["validation"]
    selected = max(validation, key=lambda model: validation[model]["f1"])
    results = {}
    for name in MODELS:
        model = saved["test"][name]
        result = from_counts(model["confusion_matrix"])
        result["recorded_roc_auc"] = model["roc_auc"]
        results[name] = result

    report = {
        "origin": "fixed-threshold metrics recomputed from the original aggregate counts",
        "threshold": saved["threshold"],
        "selected_on_validation": selected,
        "models": results,
    }
    write_json(out / "metrics.json", report)
    draw(results, out / "confusion.png")
    return report

if __name__ == "__main__":
    report = run(OUTPUT_FOLDER)
    columns = ["fp", "fn", "positive_recall", "specificity", "f1", "recorded_roc_auc"]
    print(pd.DataFrame(report["models"]).T[columns].round(4).to_string())
