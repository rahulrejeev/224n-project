"""
Chain-of-Thought + RAG forecasting strategy.

Given a prediction market question and retrieved news context, asks Gemini
to reason step-by-step before outputting a probability. The full reasoning
trace is saved for the downstream reliability classifier.

Usage:
    python -m strats.cot_rag
"""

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
)

SYSTEM_PROMPT = (
    "You are a skilled forecaster. Given a question about a future event and "
    "relevant news context, reason carefully step by step before estimating "
    "the probability that the event will resolve YES. "
    "Be calibrated: a 70% prediction should resolve YES about 70% of the time. "
    "Do NOT default to extreme probabilities — use the full range from 0.05 to 0.95."
)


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


def run_cot_rag():
    markets = load_markets()
    news = load_news()
    results: list[ForecastResult] = []

    print(f"Running CoT + RAG on {len(markets)} markets...")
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
            trace = extract_reasoning_trace(raw)

            print(f"    Probability: {prob}  (ground truth: {gt})")
            print(f"    Trace length: {len(trace)} chars")

            results.append(ForecastResult(
                market_id=mid,
                question=question,
                category=market.get("category", ""),
                strategy="cot_rag",
                probability=prob,
                reasoning_trace=trace,
                raw_response=raw,
                ground_truth=gt,
            ))

        except Exception as e:
            print(f"    ERROR: {e}")
            results.append(ForecastResult(
                market_id=mid,
                question=question,
                category=market.get("category", ""),
                strategy="cot_rag",
                probability=None,
                reasoning_trace="",
                raw_response=f"ERROR: {e}",
                ground_truth=gt,
            ))

        time.sleep(0.5)

    save_results(results, "cot_rag.json")

    # Quick summary
    valid = [r for r in results if r.probability is not None]
    print(f"\n{'='*60}")
    print(f"CoT + RAG complete: {len(valid)}/{len(results)} valid predictions")
    if valid:
        scores = [(r.probability - r.ground_truth) ** 2 for r in valid]
        mean_brier = sum(scores) / len(scores)
        print(f"Brier score: {mean_brier:.4f}  (0.25 = random, lower is better)")


if __name__ == "__main__":
    run_cot_rag()
