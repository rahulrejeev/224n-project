"""
Sentence-embedding based reasoning-trace reliability classifier.

Encodes CoT reasoning traces using a pretrained sentence-transformer,
then trains logistic regression with LOO-CV. Provides a neural baseline
to compare against the hand-crafted feature approach in logistic_reg.py.

Usage:
    python embedding_classifier.py
    python embedding_classifier.py --model all-mpnet-base-v2
    python embedding_classifier.py --threshold 0.15
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

RESULTS_DIR = Path(__file__).resolve().parent / "data" / "results"
COT_RAG_FILE = RESULTS_DIR / "cot_rag.json"
OUTPUT_DIR = RESULTS_DIR / "classifier"

BRIER_THRESHOLD = 0.25
DEFAULT_MODEL = "all-MiniLM-L6-v2"


def label_traces(traces: list[dict], threshold: float) -> list[dict]:
    """Add brier_score and label to each trace."""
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


def main():
    parser = argparse.ArgumentParser(
        description="Embedding-based reasoning-trace reliability classifier"
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help="Sentence-transformer model name")
    parser.add_argument("--threshold", type=float, default=BRIER_THRESHOLD,
                        help="Brier score threshold for accurate/inaccurate")
    parser.add_argument("--input", type=str, default=str(COT_RAG_FILE),
                        help="Path to CoT+RAG results JSON")
    args = parser.parse_args()

    # Load and label
    with open(args.input) as f:
        traces = json.load(f)
    print(f"Loaded {len(traces)} traces from {args.input}")

    labeled = label_traces(traces, args.threshold)
    if len(labeled) < 5:
        print("Too few labeled traces, aborting.")
        return

    # Encode reasoning traces
    print(f"\nEncoding traces with {args.model}...")
    encoder = SentenceTransformer(args.model)
    texts = [t["reasoning_trace"] for t in labeled]
    embeddings = encoder.encode(texts, show_progress_bar=True)

    X = np.array(embeddings)
    y = np.array([t["label"] for t in labeled])
    print(f"Embedding matrix: {X.shape[0]} samples x {X.shape[1]} dimensions")

    # LOO-CV
    scaler = StandardScaler()
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)

    loo = LeaveOneOut()
    X_scaled = scaler.fit_transform(X)

    print("\nRunning Leave-One-Out cross-validation...")
    y_pred = cross_val_predict(clf, X_scaled, y, cv=loo, method="predict")
    y_prob = cross_val_predict(clf, X_scaled, y, cv=loo, method="predict_proba")[:, 1]

    # Metrics
    acc = accuracy_score(y, y_pred)
    cm = confusion_matrix(y, y_pred)

    print(f"\n{'='*60}")
    print(f"Embedding Classifier ({args.model}) - LOO-CV Results")
    print(f"{'='*60}")
    print(f"Accuracy: {acc:.3f}")

    try:
        auc = roc_auc_score(y, y_prob)
        print(f"AUC-ROC:  {auc:.3f}")
    except ValueError:
        auc = None
        print("AUC-ROC:  N/A (single class in fold)")

    print(f"\nConfusion Matrix:")
    print(f"  Predicted:  Inaccurate  Accurate")
    print(f"  Inaccurate   {cm[0][0]:>5}     {cm[0][1]:>5}")
    print(f"  Accurate     {cm[1][0]:>5}     {cm[1][1]:>5}")
    print(f"\n{classification_report(y, y_pred, target_names=['inaccurate', 'accurate'])}")

    # Save results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "model": "embedding_logistic_regression",
        "embedding_model": args.model,
        "embedding_dim": int(X.shape[1]),
        "n_samples": len(labeled),
        "n_accurate": int(y.sum()),
        "n_inaccurate": int(len(y) - y.sum()),
        "threshold": args.threshold,
        "accuracy": float(acc),
        "auc_roc": float(auc) if auc is not None else None,
        "confusion_matrix": cm.tolist(),
    }

    out_path = OUTPUT_DIR / "embedding_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Save per-sample predictions
    predictions = []
    for i, t in enumerate(labeled):
        predictions.append({
            "market_id": t["market_id"],
            "question": t["question"],
            "brier_score": t["brier_score"],
            "label": t["label"],
            "embedding_pred": int(y_pred[i]),
            "embedding_prob": float(y_prob[i]),
        })
    with open(OUTPUT_DIR / "embedding_predictions.json", "w") as f:
        json.dump(predictions, f, indent=2)

    print(f"\nSaved to {OUTPUT_DIR}/embedding_summary.json")
    print(f"Saved to {OUTPUT_DIR}/embedding_predictions.json")


if __name__ == "__main__":
    main()
