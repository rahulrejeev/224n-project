"""
Direct prompting WITHOUT RAG forecasting strategy.

Asks Gemini for a single probability estimate with no retrieved context
and no chain-of-thought reasoning. The simplest possible baseline.

Usage:
    python -m strats.direct_no_rag
"""

import time

from strats.common import (
    ForecastResult,
    call_gemini,
    ground_truth_from_resolution,
    load_markets,
    parse_probability,
    save_results,
)

SYSTEM_PROMPT = (
    "You are a skilled forecaster. Given a question about a future event, "
    "estimate the probability that the event will resolve YES. "
    "Be calibrated: a 70% prediction should resolve YES about 70% of the time. "
    "Do NOT default to extreme probabilities — use the full range from 0.05 to 0.95."
)


def build_prompt(question: str) -> str:
    return (
        f"Question: {question}\n\n"
        f"Based on your knowledge, what is the probability this event resolves YES?\n"
        f"Respond with ONLY a decimal number between 0.0 and 1.0."
    )


def run_direct_no_rag():
    markets = load_markets()
    results: list[ForecastResult] = []

    print(f"Running Direct (no RAG) on {len(markets)} markets...")
    print()

    for i, market in enumerate(markets):
        mid = market["id"]
        question = market["question"]
        gt = ground_truth_from_resolution(market["resolution"])

        print(f"[{i+1}/{len(markets)}] {question[:70]}...")

        try:
            prompt = build_prompt(question)
            raw = call_gemini(SYSTEM_PROMPT, prompt)
            prob = parse_probability(raw)

            print(f"    Probability: {prob}  (ground truth: {gt})")

            results.append(ForecastResult(
                market_id=mid,
                question=question,
                category=market.get("category", ""),
                strategy="direct_no_rag",
                probability=prob,
                reasoning_trace="",
                raw_response=raw,
                ground_truth=gt,
            ))

        except Exception as e:
            print(f"    ERROR: {e}")
            results.append(ForecastResult(
                market_id=mid,
                question=question,
                category=market.get("category", ""),
                strategy="direct_no_rag",
                probability=None,
                reasoning_trace="",
                raw_response=f"ERROR: {e}",
                ground_truth=gt,
            ))

        time.sleep(0.5)

    save_results(results, "direct_no_rag.json")

    valid = [r for r in results if r.probability is not None]
    print(f"\n{'='*60}")
    print(f"Direct (no RAG) complete: {len(valid)}/{len(results)} valid predictions")
    if valid:
        scores = [(r.probability - r.ground_truth) ** 2 for r in valid]
        mean_brier = sum(scores) / len(scores)
        print(f"Brier score: {mean_brier:.4f}  (0.25 = random, lower is better)")


if __name__ == "__main__":
    run_direct_no_rag()
