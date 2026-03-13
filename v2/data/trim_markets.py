"""
Trim markets to exactly 10 YES + 10 NO per category, keeping only
markets that have news articles. Run after collect_markets.py and
collect_news.py.

Usage:
    python data/trim_markets.py
"""

import json
from collections import defaultdict
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent / "raw"
MARKETS_FILE = RAW_DIR / "markets.json"
NEWS_FILE = RAW_DIR / "news" / "all_news.json"

TARGET_YES = 10
TARGET_NO = 10


def main():
    with open(MARKETS_FILE) as f:
        markets = json.load(f)
    with open(NEWS_FILE) as f:
        news = json.load(f)

    print(f"Before trim: {len(markets)} markets")

    # Filter to markets with news
    with_news = [m for m in markets if len(news.get(m["id"], [])) > 0]
    without_news = len(markets) - len(with_news)
    print(f"Dropped {without_news} markets with 0 news articles")

    # Group by (category, resolution)
    buckets = defaultdict(list)
    for m in with_news:
        key = (m["category"], m["resolution"])
        buckets[key].append(m)

    # Trim each bucket
    final = []
    for cat in sorted(set(m["category"] for m in with_news)):
        yes_markets = buckets[(cat, "YES")][:TARGET_YES]
        no_markets = buckets[(cat, "NO")][:TARGET_NO]
        final.extend(yes_markets)
        final.extend(no_markets)

        y = len(yes_markets)
        n = len(no_markets)
        status = "OK" if y == TARGET_YES and n == TARGET_NO else "SHORT"
        print(f"  {cat:<15} YES:{y:>2}/{TARGET_YES}  NO:{n:>2}/{TARGET_NO}  {status}")

    # Also trim news to only keep final market IDs
    final_ids = {m["id"] for m in final}
    trimmed_news = {mid: arts for mid, arts in news.items() if mid in final_ids}

    yes_count = sum(1 for m in final if m["resolution"] == "YES")
    no_count = sum(1 for m in final if m["resolution"] == "NO")
    print(f"\nAfter trim: {len(final)} markets (YES:{yes_count} NO:{no_count})")
    print(f"News entries: {len(trimmed_news)}")

    # Save
    with open(MARKETS_FILE, "w") as f:
        json.dump(final, f, indent=2, default=str)
    with open(NEWS_FILE, "w") as f:
        json.dump(trimmed_news, f, indent=2)

    print(f"Saved to {MARKETS_FILE}")


if __name__ == "__main__":
    main()
