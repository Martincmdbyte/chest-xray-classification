"""Small shared display and file helpers; all project calculations live in projects/."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

BLUE = "#225A83"
TEAL = "#007E77"
AMBER = "#A74B19"
GRAY = "#59656C"

def setup_plot():
    plt.rcParams.update({
        "font.size": 10, "font.family": "DejaVu Sans", "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": "#24313A",
        "text.color": "#182C35", "axes.edgecolor": "#A9B5BA",
        "figure.facecolor": "white", "axes.facecolor": "white",
    })

def save_plot(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
