"""
Collect Polymarket crowd prices for each market to use as a baseline.

For each market, fetches the YES token's clobTokenId from the Gamma API,
then queries the CLOB API for price history, extracting the market price
at ~1 day before close (matching our news retrieval cutoff).

Usage:
    python collect_crowd_prices.py
"""

import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests

GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"

RAW_DIR = Path(__file__).resolve().parent / "raw"
MARKETS_FILE = RAW_DIR / "markets.json"
OUTPUT_FILE = RAW_DIR / "crowd_prices.json"


def fetch_market_details(market_id: str) -> dict | None:
    """Fetch full market details from Gamma API to get clobTokenIds."""
    try:
        resp = requests.get(f"{GAMMA_API}/markets/{market_id}")
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"    Error fetching market details: {e}")
        return None


def get_yes_token_id(market_details: dict) -> str | None:
    """Extract the YES outcome's CLOB token ID."""
    clob_ids = market_details.get("clobTokenIds")
    if not clob_ids:
        return None
    if isinstance(clob_ids, str):
        try:
            clob_ids = json.loads(clob_ids)
        except json.JSONDecodeError:
            return None

    outcomes = market_details.get("outcomes", "")
    if isinstance(outcomes, str):
        try:
            outcomes = json.loads(outcomes)
        except json.JSONDecodeError:
            return None

    # Match YES outcome to its token ID
    if isinstance(outcomes, list) and isinstance(clob_ids, list):
        for outcome, token_id in zip(outcomes, clob_ids):
            if outcome.lower() == "yes":
                return token_id

    # Fallback: first token is conventionally YES
    if isinstance(clob_ids, list) and clob_ids:
        return clob_ids[0]

    return None


def parse_timestamp(date_str: str) -> datetime | None:
    """Parse an ISO-ish date string."""
    if not date_str:
        return None
    try:
        cleaned = date_str.replace("Z", "+00:00").replace(" ", "T")
        return datetime.fromisoformat(cleaned)
    except (ValueError, TypeError):
        return None


def fetch_price_history(
    token_id: str, interval: str = "max", fidelity: int = 100
) -> list | None:
    """Fetch price history from the CLOB API."""
    try:
        params = {
            "market": token_id,
            "interval": interval,
            "fidelity": fidelity,
        }
        resp = requests.get(f"{CLOB_API}/prices-history", params=params)
        resp.raise_for_status()
        data = resp.json()
        # Handle both list and dict-wrapped responses
        if isinstance(data, dict):
            return data.get("history", data.get("prices", []))
        return data
    except Exception as e:
        print(f"    Error fetching price history: {e}")
        return None


def extract_reference_price(
    price_history: list, market: dict
) -> tuple[float | None, dict]:
    """
    Extract market probability ~1 day before close.

    Returns (price, metadata_dict).
    """
    if not price_history:
        return None, {}

    # Parse entries — handle common CLOB response formats
    history = []
    for entry in price_history:
        if isinstance(entry, dict):
            t = entry.get("t")
            p = entry.get("p")
            if t is not None and p is not None:
                history.append({"t": int(t), "p": float(p)})
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            history.append({"t": int(entry[0]), "p": float(entry[1])})

    if not history:
        return None, {}

    history.sort(key=lambda x: x["t"])

    meta = {
        "n_price_points": len(history),
        "first_ts": history[0]["t"],
        "last_ts": history[-1]["t"],
        "first_price": history[0]["p"],
        "last_price": history[-1]["p"],
    }

    # Target: 1 day before market close
    closed_dt = parse_timestamp(market.get("closed_time", ""))
    if closed_dt:
        cutoff_ts = int((closed_dt - timedelta(days=1)).timestamp())

        # Find closest price point at or before the cutoff
        best = None
        best_diff = float("inf")
        for h in history:
            if h["t"] <= cutoff_ts:
                diff = cutoff_ts - h["t"]
                if diff < best_diff:
                    best_diff = diff
                    best = h["p"]

        # If nothing before cutoff, take the closest overall
        if best is None:
            for h in history:
                diff = abs(h["t"] - cutoff_ts)
                if diff < best_diff:
                    best_diff = diff
                    best = h["p"]

        if best is not None:
            meta["method"] = "closest_to_cutoff"
            return best, meta

    # Fallback: second-to-last price (last is likely post-resolution)
    if len(history) >= 2:
        meta["method"] = "second_to_last"
        return history[-2]["p"], meta

    meta["method"] = "only_point"
    return history[-1]["p"], meta


def main():
    with open(MARKETS_FILE) as f:
        markets = json.load(f)

    print(f"Collecting crowd prices for {len(markets)} markets...")
    print(f"  API: {CLOB_API}/prices-history")
    print()

    crowd_prices = {}
    errors = []

    for i, market in enumerate(markets):
        mid = market["id"]
        question = market["question"]
        gt = 1.0 if market["resolution"].upper() == "YES" else 0.0

        print(f"[{i+1}/{len(markets)}] {question[:70]}...")

        # Step 1: Get token ID
        details = fetch_market_details(mid)
        if not details:
            errors.append(mid)
            continue

        token_id = get_yes_token_id(details)
        if not token_id:
            print("    Skipping: no YES token ID")
            errors.append(mid)
            continue

        print(f"    Token: {token_id[:30]}...")

        # Step 2: Fetch price history
        raw_history = fetch_price_history(token_id)
        if not raw_history:
            print("    Skipping: no price history returned")
            errors.append(mid)
            continue

        # Step 3: Extract reference price
        ref_price, meta = extract_reference_price(raw_history, market)
        if ref_price is not None:
            brier = (ref_price - gt) ** 2
            crowd_prices[mid] = {
                "question": question,
                "category": market.get("category", ""),
                "crowd_price": ref_price,
                "resolution": market["resolution"],
                "ground_truth": gt,
                "token_id": token_id,
                **meta,
            }
            print(f"    Price: {ref_price:.3f}  GT: {gt}  Brier: {brier:.4f}  "
                  f"({meta.get('method', '?')}, {meta.get('n_price_points', 0)} pts)")
        else:
            print("    Skipping: couldn't extract price")
            errors.append(mid)

        time.sleep(0.3)

    # Save
    with open(OUTPUT_FILE, "w") as f:
        json.dump(crowd_prices, f, indent=2)

    # Summary
    print(f"\n{'='*60}")
    print(f"Collected {len(crowd_prices)}/{len(markets)} crowd prices")
    if errors:
        print(f"Failed for {len(errors)} markets: {errors[:5]}...")

    if crowd_prices:
        brier_scores = [
            (v["crowd_price"] - v["ground_truth"]) ** 2
            for v in crowd_prices.values()
        ]
        mean_brier = sum(brier_scores) / len(brier_scores)
        print(f"Market baseline Brier score: {mean_brier:.4f}")

        # Per-category
        from collections import defaultdict
        cat_scores = defaultdict(list)
        for v in crowd_prices.values():
            cat = v.get("category", "unknown")
            cat_scores[cat].append((v["crowd_price"] - v["ground_truth"]) ** 2)

        print("\nPer-category:")
        for cat, scores in sorted(cat_scores.items()):
            print(f"  {cat:<15} Brier: {sum(scores)/len(scores):.4f}  (n={len(scores)})")

    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
