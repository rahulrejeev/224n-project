"""
Reasoning-trace reliability classifier (logistic regression).

Takes CoT reasoning traces from the forecasting pipeline, extracts
linguistic/structural features, and trains a logistic regression model
to predict whether a forecast is accurate (Brier < threshold).

Usage:
    python logistic_reg.py
    python logistic_reg.py --threshold 0.15
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    confusion_matrix,
)

# ── Paths ────────────────────────────────────────────────────────────────────
RESULTS_DIR = Path(__file__).resolve().parent / "data" / "results"
COT_RAG_FILE = RESULTS_DIR / "cot_rag.json"
OUTPUT_DIR = RESULTS_DIR / "classifier"

BRIER_THRESHOLD = 0.25  # default: Brier < 0.25 → "accurate"


# ── Feature extraction ───────────────────────────────────────────────────────

HEDGE_WORDS = {
    "might", "may", "could", "possibly", "perhaps", "likely", "unlikely",
    "probably", "uncertain", "unclear", "debatable", "questionable",
    "arguably", "potentially", "conceivably", "plausibly",
}

CERTAINTY_WORDS = {
    "definitely", "certainly", "clearly", "obviously", "undoubtedly",
    "absolutely", "surely", "inevitably", "guaranteed", "confident",
    "certain", "sure",
}

NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor", "none",
    "cannot", "won't", "don't", "doesn't", "isn't", "aren't",
}

EVIDENCE_MARKERS = {
    "according to", "research shows", "data suggests", "studies indicate",
    "evidence", "source", "report", "analysis", "survey", "statistics",
    "historically", "based on", "cited", "published",
}

CONTRAST_MARKERS = {
    "however", "but", "although", "nevertheless", "on the other hand",
    "conversely", "despite", "yet", "whereas", "while", "alternatively",
    "in contrast", "counterpoint",
}

CAUSAL_MARKERS = {
    "because", "therefore", "thus", "hence", "consequently",
    "as a result", "due to", "since", "so that", "implies",
}


def extract_features(trace: str, probability: float | None = None) -> dict[str, float]:
    """Extract a feature vector from a single reasoning trace."""
    words = trace.lower().split()
    word_count = len(words)
    sentences = [s.strip() for s in re.split(r'[.!?]+', trace) if s.strip()]
    sentence_count = len(sentences)

    word_counter = Counter(words)
    trace_lower = trace.lower()

    # Word-list counts
    hedge_count = sum(word_counter[w] for w in HEDGE_WORDS if w in word_counter)
    certainty_count = sum(word_counter[w] for w in CERTAINTY_WORDS if w in word_counter)
    negation_count = sum(word_counter[w] for w in NEGATION_WORDS if w in word_counter)

    # Marker counts (phrase-level)
    evidence_count = sum(1 for m in EVIDENCE_MARKERS if m in trace_lower)
    contrast_count = sum(1 for m in CONTRAST_MARKERS if m in trace_lower)
    causal_count = sum(1 for m in CAUSAL_MARKERS if m in trace_lower)

    # Structural features
    question_count = trace.count("?")
    numbered_items = len(re.findall(r'^\s*\d+[\.\)]\s', trace, re.MULTILINE))
    bullet_items = len(re.findall(r'^\s*[\*\-\u2022]\s', trace, re.MULTILINE))

    # Lexical features
    unique_words = len(set(words))
    lexical_diversity = unique_words / word_count if word_count > 0 else 0
    avg_sentence_len = word_count / sentence_count if sentence_count > 0 else 0

    # Numeric references (data-driven reasoning)
    numeric_count = len(re.findall(r'\b\d+\.?\d*%?\b', trace))

    # Probability extremity (distance from 0.5 — extreme predictions may signal overconfidence)
    prob_extremity = abs(probability - 0.5) if probability is not None else 0.0

    features = {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_sentence_length": avg_sentence_len,
        "lexical_diversity": lexical_diversity,
        "hedge_count": hedge_count,
        "hedge_ratio": hedge_count / word_count if word_count > 0 else 0,
        "certainty_count": certainty_count,
        "certainty_ratio": certainty_count / word_count if word_count > 0 else 0,
        "hedge_certainty_ratio": (
            hedge_count / (hedge_count + certainty_count)
            if (hedge_count + certainty_count) > 0 else 0.5
        ),
        "negation_count": negation_count,
        "evidence_count": evidence_count,
        "contrast_count": contrast_count,
        "causal_count": causal_count,
        "question_count": question_count,
        "numbered_items": numbered_items,
        "bullet_items": bullet_items,
        "structure_items": numbered_items + bullet_items,
        "numeric_references": numeric_count,
        "prob_extremity": prob_extremity,
    }

    return features


# ── Labeling ─────────────────────────────────────────────────────────────────

def label_traces(traces: list[dict], threshold: float) -> list[dict]:
    """Add brier_score and label (1=accurate, 0=inaccurate) to each trace."""
    labeled = []
    for t in traces:
        prob = t.get("probability")
        gt = t.get("ground_truth")
        if prob is None or gt is None:
            continue

        brier = (prob - gt) ** 2
        label = 1 if brier < threshold else 0
        labeled.append({**t, "brier_score": brier, "label": label})

    pos = sum(t["label"] for t in labeled)
    neg = len(labeled) - pos
    print(f"Labeled {len(labeled)} traces: {pos} accurate, {neg} inaccurate")
    print(f"  (threshold: Brier < {threshold})")
    return labeled


# ── Training & evaluation ────────────────────────────────────────────────────

def build_feature_matrix(labeled: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build X, y, feature_names from labeled traces."""
    feat_dicts = [
        extract_features(t["reasoning_trace"], t.get("probability"))
        for t in labeled
    ]
    feature_names = sorted(feat_dicts[0].keys())
    X = np.array([[fd[n] for n in feature_names] for fd in feat_dicts])
    y = np.array([t["label"] for t in labeled])
    return X, y, feature_names


def train_and_evaluate(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> dict:
    """
    Train logistic regression with Leave-One-Out cross-validation.

    LOO is appropriate here because n=50 is too small for a held-out test set.
    Each sample gets a prediction from a model that never saw it.
    """
    scaler = StandardScaler()
    model = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)

    # LOO cross-validation: predict each sample using a model trained on the other 49
    loo = LeaveOneOut()
    X_scaled = scaler.fit_transform(X)

    y_pred = cross_val_predict(model, X_scaled, y, cv=loo, method="predict")
    y_prob = cross_val_predict(model, X_scaled, y, cv=loo, method="predict_proba")[:, 1]

    # Metrics
    acc = accuracy_score(y, y_pred)
    cm = confusion_matrix(y, y_pred)

    print(f"\n{'='*60}")
    print("Leave-One-Out Cross-Validation Results")
    print(f"{'='*60}")
    print(f"Accuracy: {acc:.3f}")

    try:
        auc = roc_auc_score(y, y_prob)
        print(f"AUC-ROC:  {auc:.3f}")
    except ValueError:
        auc = None
        print("AUC-ROC:  N/A (single class)")

    print(f"\nConfusion Matrix:")
    print(f"  Predicted:  Inaccurate  Accurate")
    print(f"  Inaccurate   {cm[0][0]:>5}     {cm[0][1]:>5}")
    print(f"  Accurate     {cm[1][0]:>5}     {cm[1][1]:>5}")

    print(f"\nClassification Report:")
    print(classification_report(y, y_pred, target_names=["inaccurate", "accurate"]))

    # Train final model on all data for feature importance analysis
    model.fit(X_scaled, y)
    coefs = model.coef_[0]
    importance = sorted(
        zip(feature_names, coefs),
        key=lambda x: abs(x[1]),
        reverse=True,
    )

    print("Feature Importances (logistic regression coefficients):")
    print(f"  {'Feature':<25} {'Coef':>8}  Direction")
    print(f"  {'-'*25} {'-'*8}  {'-'*20}")
    for name, coef in importance:
        direction = "-> accurate" if coef > 0 else "-> inaccurate"
        print(f"  {name:<25} {coef:>8.3f}  {direction}")

    return {
        "accuracy": acc,
        "auc_roc": auc,
        "confusion_matrix": cm.tolist(),
        "feature_importances": importance,
        "y_pred": y_pred.tolist(),
        "y_prob": y_prob.tolist(),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Reasoning-trace reliability classifier")
    parser.add_argument("--threshold", type=float, default=BRIER_THRESHOLD,
                        help="Brier score threshold for accurate/inaccurate split")
    parser.add_argument("--input", type=str, default=str(COT_RAG_FILE),
                        help="Path to CoT+RAG results JSON")
    args = parser.parse_args()

    with open(args.input) as f:
        traces = json.load(f)
    print(f"Loaded {len(traces)} CoT+RAG traces")

    labeled = label_traces(traces, args.threshold)
    X, y, feature_names = build_feature_matrix(labeled)
    print(f"Feature matrix: {X.shape[0]} samples × {X.shape[1]} features")

    results = train_and_evaluate(X, y, feature_names)

    # Save results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save predictions alongside original data
    for i, t in enumerate(labeled):
        t["classifier_pred"] = int(results["y_pred"][i])
        t["classifier_prob"] = float(results["y_prob"][i])

    with open(OUTPUT_DIR / "predictions.json", "w") as f:
        json.dump(labeled, f, indent=2)

    # Save feature importances
    importance_data = [
        {"feature": name, "coefficient": float(coef)}
        for name, coef in results["feature_importances"]
    ]
    with open(OUTPUT_DIR / "feature_importances.json", "w") as f:
        json.dump(importance_data, f, indent=2)

    # Save summary
    summary = {
        "n_samples": len(labeled),
        "n_accurate": int(y.sum()),
        "n_inaccurate": int(len(y) - y.sum()),
        "threshold": args.threshold,
        "accuracy": results["accuracy"],
        "auc_roc": results["auc_roc"],
        "confusion_matrix": results["confusion_matrix"],
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
