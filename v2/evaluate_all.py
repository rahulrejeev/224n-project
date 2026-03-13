"""
Comprehensive evaluation: compare all forecasting strategies and classifiers.

Loads results from all strategies, crowd prices, and classifier outputs,
then prints comparison tables for the final report.

Usage:
    python evaluate_all.py
"""

import json
from collections import defaultdict
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "data" / "results"
RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"


def load_json(path: Path) -> list | dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def compute_brier(results: list[dict]) -> dict:
    """Compute overall and per-category Brier scores."""
    valid = [
        r for r in results
        if r.get("probability") is not None and r.get("ground_truth") is not None
    ]
    if not valid:
        return {}

    scores = [(r["probability"] - r["ground_truth"]) ** 2 for r in valid]
    overall = sum(scores) / len(scores)

    cat_scores = defaultdict(list)
    for r in valid:
        cat = r.get("category", "unknown")
        cat_scores[cat].append((r["probability"] - r["ground_truth"]) ** 2)

    per_cat = {
        cat: sum(s) / len(s) for cat, s in sorted(cat_scores.items())
    }

    return {
        "overall": overall,
        "n_valid": len(valid),
        "per_category": per_cat,
    }


def print_forecasting_table(all_results: dict[str, dict]):
    """Print a LaTeX-ready comparison table of forecasting strategies."""
    # Collect all categories
    all_cats = set()
    for info in all_results.values():
        all_cats.update(info.get("per_category", {}).keys())
    cats = sorted(all_cats)

    print("=" * 80)
    print("FORECASTING RESULTS")
    print("=" * 80)

    # Header
    header = f"{'Strategy':<25} {'Overall':>8} {'N':>4}"
    for cat in cats:
        header += f" {cat[:8]:>8}"
    print(header)
    print("-" * len(header))

    for name, info in all_results.items():
        row = f"{name:<25} {info['overall']:>8.4f} {info['n_valid']:>4}"
        for cat in cats:
            val = info.get("per_category", {}).get(cat)
            row += f" {val:>8.4f}" if val is not None else f" {'---':>8}"
        print(row)

    print()


def print_classifier_table(classifiers: dict[str, dict]):
    """Print comparison of classifier models."""
    print("=" * 80)
    print("CLASSIFIER RESULTS (Reasoning-Trace Reliability)")
    print("=" * 80)

    header = f"{'Model':<35} {'Acc':>6} {'AUC':>6} {'N':>4} {'Pos':>4} {'Neg':>4}"
    print(header)
    print("-" * len(header))

    for name, info in classifiers.items():
        acc = info.get("accuracy", 0)
        auc = info.get("auc_roc")
        auc_str = f"{auc:.3f}" if auc is not None else "N/A"
        n = info.get("n_samples", 0)
        pos = info.get("n_accurate", 0)
        neg = info.get("n_inaccurate", 0)
        print(f"{name:<35} {acc:>6.3f} {auc_str:>6} {n:>4} {pos:>4} {neg:>4}")

    print()


def main():
    print()

    # ── Forecasting strategies ──────────────────────────────────────────────
    strategies = {}

    # Naive baseline
    markets = load_json(RAW_DIR / "markets.json")
    if markets:
        naive = [
            {"probability": 0.5, "ground_truth": 1.0 if m["resolution"].upper() == "YES" else 0.0,
             "category": m.get("category", "")}
            for m in markets
        ]
        strategies["Naive (p=0.5)"] = compute_brier(naive)

    # Crowd-price baseline
    crowd = load_json(RAW_DIR / "crowd_prices.json")
    if crowd:
        crowd_list = [
            {"probability": v["crowd_price"], "ground_truth": v["ground_truth"],
             "category": v.get("category", "")}
            for v in crowd.values()
        ]
        strategies["Market price"] = compute_brier(crowd_list)

    # LLM strategies
    for fname, label in [
        ("direct_no_rag.json", "Direct (no RAG)"),
        ("cot_no_rag.json", "CoT (no RAG)"),
        ("direct_rag.json", "Direct + RAG"),
        ("cot_rag.json", "CoT + RAG"),
        ("self_consistency_rag.json", "Self-Consistency + RAG"),
    ]:
        data = load_json(RESULTS_DIR / fname)
        if data:
            strategies[label] = compute_brier(data)

    if strategies:
        print_forecasting_table(strategies)

    # ── Classifiers ─────────────────────────────────────────────────────────
    classifiers = {}

    feat_summary = load_json(RESULTS_DIR / "classifier" / "summary.json")
    if feat_summary:
        classifiers["Feature-based LogReg"] = feat_summary

    emb_summary = load_json(RESULTS_DIR / "classifier" / "embedding_summary.json")
    if emb_summary:
        classifiers[f"Embedding LogReg ({emb_summary.get('embedding_model', '?')})"] = emb_summary

    if classifiers:
        print_classifier_table(classifiers)

    # ── Key comparisons for the paper ───────────────────────────────────────
    print("=" * 80)
    print("KEY COMPARISONS")
    print("=" * 80)

    if "Naive (p=0.5)" in strategies and "CoT + RAG" in strategies:
        naive_b = strategies["Naive (p=0.5)"]["overall"]
        cot_b = strategies["CoT + RAG"]["overall"]
        improvement = (naive_b - cot_b) / naive_b * 100
        print(f"CoT+RAG vs Naive:    {cot_b:.4f} vs {naive_b:.4f}  "
              f"({improvement:+.1f}% improvement)")

    if "CoT (no RAG)" in strategies and "CoT + RAG" in strategies:
        norag_b = strategies["CoT (no RAG)"]["overall"]
        cot_b = strategies["CoT + RAG"]["overall"]
        diff = (norag_b - cot_b) / norag_b * 100
        print(f"CoT+RAG vs CoT(noRAG): {cot_b:.4f} vs {norag_b:.4f}  "
              f"({diff:+.1f}% improvement from RAG)")

    if "Market price" in strategies and "CoT + RAG" in strategies:
        mkt_b = strategies["Market price"]["overall"]
        cot_b = strategies["CoT + RAG"]["overall"]
        diff = (mkt_b - cot_b) / mkt_b * 100
        print(f"CoT+RAG vs Market:   {cot_b:.4f} vs {mkt_b:.4f}  "
              f"({diff:+.1f}%)")

    if "CoT + RAG" in strategies and "Self-Consistency + RAG" in strategies:
        cot_b = strategies["CoT + RAG"]["overall"]
        sc_b = strategies["Self-Consistency + RAG"]["overall"]
        diff = (cot_b - sc_b) / cot_b * 100
        print(f"SC+RAG vs CoT+RAG:   {sc_b:.4f} vs {cot_b:.4f}  "
              f"({diff:+.1f}%)")

    if len(classifiers) >= 2:
        items = list(classifiers.items())
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                n1, c1 = items[i]
                n2, c2 = items[j]
                print(f"{n1} acc={c1['accuracy']:.3f} AUC={c1.get('auc_roc', 'N/A')}  vs  "
                      f"{n2} acc={c2['accuracy']:.3f} AUC={c2.get('auc_roc', 'N/A')}")

    print()


if __name__ == "__main__":
    main()
