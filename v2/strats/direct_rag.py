"""
Direct + RAG forecasting strategy.

Given a prediction market question and retrieved news context, asks Gemini
to output a single probability estimate (no chain-of-thought reasoning).

Usage:
    python -m strats.direct_rag
"""

import time

from strats.common import (
    ForecastResult,
    call_gemini,
    get_context_for_market,
    ground_truth_from_resolution,
    load_markets,
    load_news,
    parse_probability,
    save_results,
)

SYSTEM_PROMPT = (
    "You are a skilled forecaster. Given a question about a future event and "
    "relevant news context, estimate the probability that the event will resolve YES. "
    "Be calibrated: a 70% prediction should resolve YES about 70% of the time. "
    "Do NOT default to extreme probabilities — use the full range from 0.05 to 0.95."
)


def build_prompt(question: str, context: str) -> str:
    return (
        f"Question: {question}\n\n"
        f"Relevant context:\n{context}\n\n"
        f"Based on the context above, what is the probability this event resolves YES?\n"
        f"Respond with ONLY a decimal number between 0.0 and 1.0."
    )


def run_direct_rag():
    markets = load_markets()
    news = load_news()
    results: list[ForecastResult] = []

    print(f"Running Direct + RAG on {len(markets)} markets...")
    print()

    for i, market in enumerate(markets):
        mid = market["id"]
        question = market["question"]
        context = get_context_for_market(mid, news)
        gt = ground_truth_from_resolution(market["resolution"])

        print(f"[{i+1}/{len(markets)}] {question[:70]}...")

        try:
            prompt = build_prompt(question, context)
            raw = call_gemini(SYSTEM_PROMPT, prompt)
            prob = parse_probability(raw)

            print(f"    Probability: {prob}  (ground truth: {gt})")

            results.append(ForecastResult(
                market_id=mid,
                question=question,
                category=market.get("category", ""),
                strategy="direct_rag",
                probability=prob,
                reasoning_trace="",  # no reasoning in direct mode
                raw_response=raw,
                ground_truth=gt,
            ))

        except Exception as e:
            print(f"    ERROR: {e}")
            results.append(ForecastResult(
                market_id=mid,
                question=question,
                category=market.get("category", ""),
                strategy="direct_rag",
                probability=None,
                reasoning_trace="",
                raw_response=f"ERROR: {e}",
                ground_truth=gt,
            ))

        time.sleep(0.5)

    save_results(results, "direct_rag.json")

    # Quick summary
    valid = [r for r in results if r.probability is not None]
    print(f"\n{'='*60}")
    print(f"Direct + RAG complete: {len(valid)}/{len(results)} valid predictions")
    if valid:
        scores = [(r.probability - r.ground_truth) ** 2 for r in valid]
        mean_brier = sum(scores) / len(scores)
        print(f"Brier score: {mean_brier:.4f}  (0.25 = random, lower is better)")


if __name__ == "__main__":
    run_direct_rag()
