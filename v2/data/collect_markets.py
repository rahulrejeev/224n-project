"""
Collect ~50 resolved binary markets from Polymarket across diverse categories.

Uses the Gamma API (https://gamma-api.polymarket.com) to fetch closed markets
that resolved after January 2025. Markets are classified into categories using
keyword matching on question text, then sampled to ensure diversity.
"""

import json
import re
import time
from datetime import datetime
from pathlib import Path

import requests

GAMMA_API = "https://gamma-api.polymarket.com"

# ── Configuration ────────────────────────────────────────────────────────────
TARGET_TOTAL = 150
PER_CATEGORY_TARGET = 30
PER_CATEGORY_YES = 15  # over-collect, trim to 10 after news filtering
PER_CATEGORY_NO = 15
END_DATE_MIN = "2025-01-01T00:00:00Z"
END_DATE_MAX = "2026-02-26T00:00:00Z"
MIN_VOLUME = 10_000  # filter out trivial markets
MIN_WINDOW_DAYS = 14  # skip markets with <14 day search windows (no news)

OUTPUT_DIR = Path(__file__).resolve().parent / "raw"
OUTPUT_FILE = OUTPUT_DIR / "markets.json"

# ── Category classification via keyword matching ─────────────────────────────
# Each category has keywords matched against the question + event title.
CATEGORIES = {
    "politics": [
        r"trump", r"biden", r"elect", r"president", r"congress", r"senat",
        r"governor", r"mayor", r"democrat", r"republican", r"gop",
        r"inaugurat", r"impeach", r"vote\b", r"ballot", r"political",
        r"white house", r"parliament", r"prime minister", r"legislation",
        r"executive order", r"government shutdown", r"debt ceiling",
        r"cabinet", r"supreme court", r"scotus",
    ],
    "crypto": [
        r"bitcoin", r"btc", r"ethereum", r"eth\b", r"solana", r"sol\b",
        r"crypto", r"token", r"defi", r"nft", r"blockchain", r"binance",
        r"coinbase", r"fdv", r"airdrop", r"memecoin", r"altcoin",
        r"stablecoin", r"usdc", r"usdt", r"dogecoin", r"xrp",
    ],
    "sports": [
        r"nba", r"nfl", r"mlb", r"nhl", r"super bowl", r"world series",
        r"championship", r"playoffs", r"finals", r"mvp", r"win the\b",
        r"ufc", r"mma", r"boxing", r"premier league", r"champions league",
        r"march madness", r"draft pick", r"world cup",
    ],
    "science_tech": [
        r"\bai\b", r"artificial intelligence", r"openai", r"gpt", r"llm",
        r"spacex", r"nasa", r"launch", r"starship", r"tesla",
        r"apple", r"google", r"meta\b", r"microsoft", r"nvidia",
        r"tiktok", r"ban\b.*app", r"fda", r"vaccine", r"virus",
        r"climate", r"earthquake", r"hurricane", r"wildfire", r"asteroid",
        r"bird flu", r"h5n1", r"pandemic",
    ],
    "economics": [
        r"fed\b", r"interest rate", r"inflation", r"gdp", r"recession",
        r"tariff", r"trade war", r"stock market", r"s&p", r"nasdaq",
        r"dow jones", r"unemployment", r"jobs report", r"cpi\b",
        r"treasury", r"bond", r"oil price", r"opec", r"sanctions",
    ],
}


def classify_market(question: str, event_title: str = "") -> str | None:
    """Classify a market into a category based on keyword matching."""
    text = f"{question} {event_title}".lower()
    scores = {}
    for category, patterns in CATEGORIES.items():
        score = sum(1 for p in patterns if re.search(p, text))
        if score > 0:
            scores[category] = score
    if not scores:
        return None
    return max(scores, key=scores.get)


def fetch_markets_page(limit: int = 100, offset: int = 0) -> list[dict]:
    """Fetch one page of closed markets from the Gamma API."""
    params = {
        "limit": limit,
        "offset": offset,
        "closed": True,
        "end_date_min": END_DATE_MIN,
        "end_date_max": END_DATE_MAX,
        "order": "volumeNum",
        "ascending": False,
    }
    resp = requests.get(f"{GAMMA_API}/markets", params=params)
    resp.raise_for_status()
    return resp.json()


def is_valid_binary_resolved(market: dict) -> bool:
    """Check that a market is binary (Yes/No), resolved, and has enough volume."""
    # Must be resolved
    if market.get("umaResolutionStatus") != "resolved":
        return False

    # Must be binary Yes/No
    outcomes = market.get("outcomes", "")
    if isinstance(outcomes, str):
        try:
            outcomes = json.loads(outcomes)
        except (json.JSONDecodeError, TypeError):
            return False
    if not isinstance(outcomes, list) or len(outcomes) != 2:
        return False
    outcome_set = {o.lower() for o in outcomes}
    if outcome_set != {"yes", "no"}:
        return False

    # Must have a clear resolution (prices at 0 or 1)
    prices = market.get("outcomePrices", "")
    if isinstance(prices, str):
        try:
            prices = json.loads(prices)
        except (json.JSONDecodeError, TypeError):
            return False
    if not prices or len(prices) != 2:
        return False
    try:
        p0, p1 = float(prices[0]), float(prices[1])
    except (ValueError, TypeError):
        return False
    if not ((p0 in (0, 1)) and (p1 in (0, 1)) and (p0 + p1 == 1)):
        return False

    # Minimum volume filter
    volume = market.get("volumeNum", 0) or 0
    if volume < MIN_VOLUME:
        return False

    # Minimum search window — markets that open and close quickly have no news
    created = market.get("createdAt", "")
    closed = market.get("closedTime", "") or market.get("endDate", "")
    if created and closed:
        try:
            c1 = datetime.fromisoformat(created.replace("Z", "+00:00").replace(" ", "T"))
            c2 = datetime.fromisoformat(closed.replace("Z", "+00:00").replace(" ", "T"))
            if (c2 - c1).days < MIN_WINDOW_DAYS:
                return False
        except (ValueError, TypeError):
            pass

    return True


def extract_resolution(market: dict) -> str:
    """Determine whether the market resolved YES or NO."""
    outcomes = market.get("outcomes", "")
    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)
    prices = market.get("outcomePrices", "")
    if isinstance(prices, str):
        prices = json.loads(prices)
    # The outcome whose price is 1.0 is the resolution
    for outcome, price in zip(outcomes, prices):
        if float(price) == 1.0:
            return outcome.upper()
    return "UNKNOWN"


def parse_market(market: dict, category: str) -> dict:
    """Extract the fields we need from a raw market object."""
    outcomes = market.get("outcomes", "")
    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)

    prices = market.get("outcomePrices", "")
    if isinstance(prices, str):
        prices = json.loads(prices)

    event_title = ""
    events = market.get("events", [])
    if events:
        event_title = events[0].get("title", "")

    return {
        "id": market["id"],
        "question": market["question"],
        "description": market.get("description", ""),
        "outcomes": outcomes,
        "resolution": extract_resolution(market),
        "final_prices": [float(p) for p in prices],
        "end_date": market.get("endDate", ""),
        "created_at": market.get("createdAt", ""),
        "closed_time": market.get("closedTime", ""),
        "volume": market.get("volumeNum", 0),
        "category": category,
        "event_title": event_title,
        "slug": market.get("slug", ""),
    }


def collect_markets() -> list[dict]:
    """
    Paginate through the Gamma API and collect resolved binary markets,
    balanced across categories AND resolutions (YES/NO).
    """
    # Separate YES/NO buckets per category
    yes_buckets: dict[str, list[dict]] = {cat: [] for cat in CATEGORIES}
    no_buckets: dict[str, list[dict]] = {cat: [] for cat in CATEGORIES}
    seen_ids = set()

    offset = 0
    page_size = 100
    max_pages = 50  # higher limit to find enough YES markets

    print(f"Collecting ~{TARGET_TOTAL} resolved binary markets from Polymarket...")
    print(f"  Target per category: {PER_CATEGORY_YES} YES + {PER_CATEGORY_NO} NO = {PER_CATEGORY_TARGET}")
    print(f"  Date range: {END_DATE_MIN} to {END_DATE_MAX}")
    print(f"  Min volume: ${MIN_VOLUME:,}")
    print(f"  Categories: {list(CATEGORIES.keys())}")
    print()

    for page in range(max_pages):
        raw = fetch_markets_page(limit=page_size, offset=offset)
        if not raw:
            print("  No more markets returned, stopping.")
            break

        for m in raw:
            mid = m.get("id")
            if mid in seen_ids:
                continue
            seen_ids.add(mid)

            if not is_valid_binary_resolved(m):
                continue

            question = m.get("question", "")
            event_title = ""
            events = m.get("events", [])
            if events:
                event_title = events[0].get("title", "")

            category = classify_market(question, event_title)
            if category is None:
                continue

            parsed = parse_market(m, category)
            resolution = parsed["resolution"]

            if resolution == "YES" and len(yes_buckets[category]) < PER_CATEGORY_YES:
                yes_buckets[category].append(parsed)
            elif resolution == "NO" and len(no_buckets[category]) < PER_CATEGORY_NO:
                no_buckets[category].append(parsed)

        # Status
        yes_counts = {cat: len(ms) for cat, ms in yes_buckets.items()}
        no_counts = {cat: len(ms) for cat, ms in no_buckets.items()}
        total_yes = sum(yes_counts.values())
        total_no = sum(no_counts.values())
        total = total_yes + total_no
        print(f"  Page {page + 1}: scanned {offset + len(raw)}, "
              f"collected {total} (Y:{total_yes} N:{total_no}) | "
              f"Y:{yes_counts} N:{no_counts}")

        # Stop early if all buckets are full
        all_full = all(
            len(yes_buckets[cat]) >= PER_CATEGORY_YES and
            len(no_buckets[cat]) >= PER_CATEGORY_NO
            for cat in CATEGORIES
        )
        if all_full:
            print("  All category+resolution buckets full!")
            break

        if total >= TARGET_TOTAL:
            print(f"  Reached {TARGET_TOTAL} markets!")
            break

        offset += page_size
        time.sleep(0.3)

    # Combine all buckets
    all_markets = []
    for cat in CATEGORIES:
        all_markets.extend(yes_buckets[cat])
        all_markets.extend(no_buckets[cat])

    return all_markets


def print_summary(markets: list[dict]):
    """Print a summary of collected markets."""
    print(f"\n{'='*60}")
    print(f"Collected {len(markets)} markets total")
    print(f"{'='*60}")

    # Category breakdown
    from collections import Counter
    cat_counts = Counter(m["category"] for m in markets)
    for cat, count in sorted(cat_counts.items()):
        print(f"  {cat:<15} {count:>3} markets")

    # Resolution balance
    res_counts = Counter(m["resolution"] for m in markets)
    print(f"\nResolution balance: {dict(res_counts)}")

    # Volume stats
    volumes = [m["volume"] for m in markets]
    print(f"Volume range: ${min(volumes):,.0f} - ${max(volumes):,.0f}")
    print(f"Median volume: ${sorted(volumes)[len(volumes)//2]:,.0f}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    markets = collect_markets()
    print_summary(markets)

    with open(OUTPUT_FILE, "w") as f:
        json.dump(markets, f, indent=2, default=str)
    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
