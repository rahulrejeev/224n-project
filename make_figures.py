"""Generate figures for the final report."""

import json
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "v2" / "data"
RESULTS_DIR = DATA_DIR / "results"
RAW_DIR = DATA_DIR / "raw"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Colors
BLUE = "#2563EB"
ORANGE = "#EA580C"
GREEN = "#16A34A"
RED = "#DC2626"
PURPLE = "#7C3AED"
GRAY = "#6B7280"
TEAL = "#0D9488"


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ── Load all data ────────────────────────────────────────────────────────────

markets = load_json(RAW_DIR / "markets.json")

strategies = {
    "Direct\n(no RAG)": load_json(RESULTS_DIR / "direct_no_rag.json"),
    "CoT\n(no RAG)": load_json(RESULTS_DIR / "cot_no_rag.json"),
    "Direct\n+ RAG": load_json(RESULTS_DIR / "direct_rag.json"),
    "CoT\n+ RAG": load_json(RESULTS_DIR / "cot_rag.json"),
    "SC\n+ RAG": load_json(RESULTS_DIR / "self_consistency_rag.json"),
}

classifier_features = load_json(RESULTS_DIR / "classifier" / "feature_importances.json")
classifier_preds = load_json(RESULTS_DIR / "classifier" / "predictions.json")


def brier(results):
    valid = [r for r in results if r.get("probability") is not None and r.get("ground_truth") is not None]
    return sum((r["probability"] - r["ground_truth"]) ** 2 for r in valid) / len(valid)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1: Strategy comparison bar chart
# ══════════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(8, 4.5))

names = ["Naive\n(p=0.5)"] + list(strategies.keys())
scores = [0.25] + [brier(s) for s in strategies.values()]
colors = [GRAY, ORANGE, ORANGE, BLUE, BLUE, PURPLE]

bars = ax.bar(names, scores, color=colors, width=0.6, edgecolor="white", linewidth=1.5)

# Add value labels on bars
for bar, score in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f"{score:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

# Naive baseline line
ax.axhline(y=0.25, color=GRAY, linestyle="--", linewidth=1, alpha=0.7, label="Naive baseline (0.25)")

# Formatting
ax.set_ylabel("Brier Score (lower is better)", fontsize=12)
ax.set_title("Forecasting Strategy Comparison", fontsize=14, fontweight="bold", pad=15)
ax.set_ylim(0, 0.35)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="x", labelsize=10)
ax.tick_params(axis="y", labelsize=10)

# Legend for color meaning
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=GRAY, label="Baseline"),
    Patch(facecolor=ORANGE, label="No RAG"),
    Patch(facecolor=BLUE, label="With RAG"),
    Patch(facecolor=PURPLE, label="Self-Consistency + RAG"),
]
ax.legend(handles=legend_elements, loc="upper right", fontsize=9, framealpha=0.9)

plt.tight_layout()
plt.savefig(FIG_DIR / "strategy_comparison.pdf", dpi=300, bbox_inches="tight")
plt.savefig(FIG_DIR / "strategy_comparison.png", dpi=300, bbox_inches="tight")
print("Saved strategy_comparison")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2: Calibration plot (CoT+RAG)
# ══════════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(6, 6))

# Use CoT+RAG as the main strategy
cot_rag = strategies["CoT\n+ RAG"]
direct_rag = strategies["Direct\n+ RAG"]

for label, data, color, marker in [
    ("CoT + RAG", cot_rag, BLUE, "o"),
    ("Direct + RAG", direct_rag, TEAL, "s"),
]:
    probs = [r["probability"] for r in data if r["probability"] is not None]
    gts = [r["ground_truth"] for r in data if r["probability"] is not None]

    # Bin predictions
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = []
    bin_freqs = []
    bin_counts = []

    for j in range(n_bins):
        low, high = bin_edges[j], bin_edges[j + 1]
        mask = [(low <= p < high) or (j == n_bins - 1 and p == high) for p in probs]
        bin_gts = [g for g, m in zip(gts, mask) if m]
        if bin_gts:
            bin_centers.append((low + high) / 2)
            bin_freqs.append(sum(bin_gts) / len(bin_gts))
            bin_counts.append(len(bin_gts))

    sizes = [max(30, min(200, c * 8)) for c in bin_counts]
    ax.scatter(bin_centers, bin_freqs, s=sizes, color=color, marker=marker,
               zorder=3, label=label, edgecolors="white", linewidth=1)

# Perfect calibration line
ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, alpha=0.5, label="Perfect calibration")

# Formatting
ax.set_xlabel("Predicted Probability", fontsize=12)
ax.set_ylabel("Observed Frequency", fontsize=12)
ax.set_title("Calibration Plot", fontsize=14, fontweight="bold", pad=15)
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
ax.set_aspect("equal")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(fontsize=10, loc="lower right")
ax.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig(FIG_DIR / "calibration.pdf", dpi=300, bbox_inches="tight")
plt.savefig(FIG_DIR / "calibration.png", dpi=300, bbox_inches="tight")
print("Saved calibration")


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3: Feature importance horizontal bar chart
# ══════════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(7, 6))

# Sort by absolute coefficient
feats = sorted(classifier_features, key=lambda x: abs(x["coefficient"]))
names = [f["feature"].replace("_", " ").title() for f in feats]
coefs = [f["coefficient"] for f in feats]
colors_feat = [GREEN if c > 0 else RED for c in coefs]

bars = ax.barh(names, coefs, color=colors_feat, height=0.7, edgecolor="white", linewidth=0.8)

# Zero line
ax.axvline(x=0, color="black", linewidth=0.8)

# Formatting
ax.set_xlabel("Logistic Regression Coefficient", fontsize=12)
ax.set_title("Classifier Feature Importance", fontsize=14, fontweight="bold", pad=15)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.tick_params(axis="y", labelsize=9)

# Legend
legend_elements = [
    Patch(facecolor=GREEN, label="→ Accurate forecast"),
    Patch(facecolor=RED, label="→ Inaccurate forecast"),
]
ax.legend(handles=legend_elements, loc="lower right", fontsize=10, framealpha=0.9)

plt.tight_layout()
plt.savefig(FIG_DIR / "feature_importance.pdf", dpi=300, bbox_inches="tight")
plt.savefig(FIG_DIR / "feature_importance.png", dpi=300, bbox_inches="tight")
print("Saved feature_importance")

print(f"\nAll figures saved to {FIG_DIR}/")
