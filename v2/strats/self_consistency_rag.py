"""
Self-Consistency + RAG forecasting strategy.

Generates N independent CoT reasoning traces per market at higher temperature,
then aggregates by averaging probabilities. Implements the self-consistency
approach from Wang et al. (2022).

Usage:
    python -m strats.self_consistency_rag
    python -m strats.self_consistency_rag --samples 10
"""

import argparse
import json
import time

from strats.common import (
    ForecastResult,
    call_gemini,
    extract_reasoning_trace,
    get_context_for_market,
    ground_truth_from_resolution,
    load_markets,
    load_news,
    parse_probability,
    save_results,
    RESULTS_DIR,
)

# Same CoT prompt as cot_rag.py
SYSTEM_PROMPT = (
    "You are a skilled forecaster. Given a question about a future event and "
    "relevant news context, reason carefully step by step before estimating "
    "the probability that the event will resolve YES. "
    "Be calibrated: a 70% prediction should resolve YES about 70% of the time. "
    "Do NOT default to extreme probabilities — use the full range from 0.05 to 0.95."
)

SC_TEMPERATURE = 1.0  # higher temperature for diverse reasoning paths
N_SAMPLES = 5


def build_prompt(question: str, context: str) -> str:
    return (
        f"Question: {question}\n\n"
        f"Relevant context:\n{context}\n\n"
        f"Think through this step by step:\n"
        f"1. What are the key factors that would make this resolve YES?\n"
        f"2. What are the key factors that would make this resolve NO?\n"
        f"3. What does the available evidence suggest?\n"
        f"4. Are there any important uncertainties or conflicting signals?\n\n"
        f"After your analysis, state your final probability on a new line in "
        f"exactly this format:\nPROBABILITY: <number between 0.0 and 1.0>"
    )


def run_self_consistency(n_samples: int = N_SAMPLES):
    markets = load_markets()
    news = load_news()
    aggregated_results: list[ForecastResult] = []
    all_samples: list[dict] = []

    print(f"Running Self-Consistency + RAG on {len(markets)} markets...")
    print(f"  Samples per market: {n_samples}")
    print(f"  Temperature: {SC_TEMPERATURE}")
    print()

    for i, market in enumerate(markets):
        mid = market["id"]
        question = market["question"]
        context = get_context_for_market(mid, news)
        gt = ground_truth_from_resolution(market["resolution"])

        print(f"[{i+1}/{len(markets)}] {question[:70]}...")

        sample_probs = []
        sample_traces = []

        for s in range(n_samples):
            try:
                prompt = build_prompt(question, context)
                raw = call_gemini(SYSTEM_PROMPT, prompt, temperature=SC_TEMPERATURE)
                prob = parse_probability(raw)
                trace = extract_reasoning_trace(raw)

                if prob is not None:
                    sample_probs.append(prob)
                    sample_traces.append(trace)

                all_samples.append({
                    "market_id": mid,
                    "sample_idx": s,
                    "probability": prob,
                    "reasoning_trace": trace,
                    "raw_response": raw,
                })

            except Exception as e:
                print(f"    Sample {s+1} ERROR: {e}")

            time.sleep(0.3)

        # Aggregate by averaging
        if sample_probs:
            avg_prob = sum(sample_probs) / len(sample_probs)
            combined_trace = sample_traces[0] if sample_traces else ""
            std_dev = (
                (sum((p - avg_prob) ** 2 for p in sample_probs) / len(sample_probs)) ** 0.5
                if len(sample_probs) > 1 else 0.0
            )
            print(f"    {len(sample_probs)}/{n_samples} valid, "
                  f"avg: {avg_prob:.3f}, std: {std_dev:.3f}")
        else:
            avg_prob = None
            combined_trace = ""
            print("    No valid samples")

        aggregated_results.append(ForecastResult(
            market_id=mid,
            question=question,
            category=market.get("category", ""),
            strategy="self_consistency_rag",
            probability=avg_prob,
            reasoning_trace=combined_trace,
            raw_response=f"Aggregated from {len(sample_probs)} samples",
            ground_truth=gt,
        ))

    # Save aggregated results
    save_results(aggregated_results, "self_consistency_rag.json")

    # Save all individual samples
    samples_path = RESULTS_DIR / "self_consistency_samples.json"
    with open(samples_path, "w") as f:
        json.dump(all_samples, f, indent=2)
    print(f"Saved {len(all_samples)} individual samples to {samples_path}")

    # Summary
    valid = [r for r in aggregated_results if r.probability is not None]
    print(f"\n{'='*60}")
    print(f"Self-Consistency + RAG complete: {len(valid)}/{len(aggregated_results)} valid")
    if valid:
        scores = [(r.probability - r.ground_truth) ** 2 for r in valid]
        mean_brier = sum(scores) / len(scores)
        print(f"Brier score: {mean_brier:.4f}  (0.25 = random, lower is better)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=N_SAMPLES,
                        help="Number of CoT samples per market")
    args = parser.parse_args()
    run_self_consistency(n_samples=args.samples)
