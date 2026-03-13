"""
Retrieve time-filtered news articles for each market using Serper.dev (Google Search API).

Requires environment variable:
    SERPER_API_KEY  – API key from serper.dev

Free tier: 2,500 queries.  50 markets × 1 query each = 50 queries.
"""

import json
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests

# ── Configuration ────────────────────────────────────────────────────────────
API_KEY = os.getenv("SERPER_API_KEY", "")

ARTICLES_PER_MARKET = 5
SEARCH_WINDOW_DAYS_BEFORE_CLOSE = 1  # stop searching 1 day before close
DATE_FLOOR = "2025-01-01"

SERPER_NEWS_URL = "https://google.serper.dev/news"

RAW_DIR = Path(__file__).resolve().parent / "raw"
MARKETS_FILE = RAW_DIR / "markets.json"
NEWS_DIR = RAW_DIR / "news"
NEWS_INDEX_FILE = NEWS_DIR / "all_news.json"


# ── Helpers ──────────────────────────────────────────────────────────────────

def parse_date(date_str: str) -> datetime | None:
    """Parse an ISO-ish date string into a datetime."""
    if not date_str:
        return None
    try:
        cleaned = date_str.replace("Z", "+00:00").replace(" ", "T")
        return datetime.fromisoformat(cleaned)
    except (ValueError, TypeError):
        return None


def compute_search_window(market: dict) -> tuple[datetime, datetime]:
    """
    Return (start, cutoff) datetimes for filtering articles.

    - start:  max(market created_at, DATE_FLOOR)
    - cutoff: closed_time - 1 day  (articles must predate resolution)
    """
    created = parse_date(market.get("created_at", ""))
    floor = datetime.fromisoformat(DATE_FLOOR + "T00:00:00+00:00")
    start = created if (created and created > floor) else floor

    closed = parse_date(market.get("closed_time", ""))
    end = parse_date(market.get("end_date", ""))
    cutoff = closed or end
    if cutoff:
        cutoff = cutoff - timedelta(days=SEARCH_WINDOW_DAYS_BEFORE_CLOSE)
    else:
        cutoff = datetime.now().astimezone()

    if start >= cutoff:
        start = cutoff - timedelta(days=30)

    return start, cutoff


def build_search_query(market: dict) -> str:
    """Turn a market question into a search query."""
    q = market["question"]
    q = re.sub(r"^Will\s+", "", q, flags=re.IGNORECASE)
    q = q.replace("?", "").strip()
    if len(q) > 150:
        q = q[:150]
    return q


def search_serper_news(
    query: str,
    num_results: int = 10,
) -> list[dict]:
    """
    Query Serper.dev news endpoint and return results.

    Serper's /news endpoint returns Google News results with dates.
    """
    headers = {
        "X-API-KEY": API_KEY,
        "Content-Type": "application/json",
    }
    payload = {
        "q": query,
        "num": num_results,
        "gl": "us",
        "hl": "en",
    }

    resp = requests.post(SERPER_NEWS_URL, json=payload, headers=headers)
    resp.raise_for_status()
    data = resp.json()

    results = []
    for item in data.get("news", []):
        results.append({
            "title": item.get("title", ""),
            "url": item.get("link", ""),
            "snippet": item.get("snippet", ""),
            "source": item.get("source", ""),
            "published_at": item.get("date", ""),
        })

    return results


def filter_by_date(articles: list[dict], start: datetime, cutoff: datetime) -> list[dict]:
    """
    Filter articles to those published within the search window.

    Serper returns a human-readable date like "2 days ago" or "Jan 15, 2025".
    We do best-effort parsing; articles without parseable dates are kept
    (better to include than miss relevant coverage).
    """
    filtered = []
    for art in articles:
        date_str = art.get("published_at", "")
        if not date_str:
            filtered.append(art)
            continue

        # Try parsing common formats
        parsed = None
        for fmt in ("%b %d, %Y", "%B %d, %Y", "%Y-%m-%d", "%m/%d/%Y"):
            try:
                parsed = datetime.strptime(date_str, fmt).replace(
                    tzinfo=start.tzinfo
                )
                break
            except ValueError:
                continue

        # Handle relative dates like "3 hours ago", "2 days ago"
        if parsed is None and "ago" in date_str.lower():
            filtered.append(art)  # recent, likely within window
            continue

        if parsed is None:
            filtered.append(art)  # can't parse, keep it
            continue

        if start <= parsed <= cutoff:
            filtered.append(art)

    return filtered


def collect_news_for_market(market: dict) -> list[dict]:
    """Collect up to ARTICLES_PER_MARKET news articles for a single market."""
    query = build_search_query(market)
    start, cutoff = compute_search_window(market)

    try:
        # Fetch more than needed so we have room after date filtering
        results = search_serper_news(query=query, num_results=10)
    except requests.exceptions.HTTPError as e:
        print(f"    HTTP error: {e}")
        if e.response is not None:
            print(f"    Response: {e.response.text[:300]}")
        return []
    except Exception as e:
        print(f"    Error: {e}")
        return []

    filtered = filter_by_date(results, start, cutoff)
    return filtered[:ARTICLES_PER_MARKET]


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    if not API_KEY:
        print("Error: Set SERPER_API_KEY environment variable.")
        print("  Get one at: https://serper.dev")
        sys.exit(1)

    NEWS_DIR.mkdir(parents=True, exist_ok=True)

    with open(MARKETS_FILE) as f:
        markets = json.load(f)

    print(f"Collecting news for {len(markets)} markets via Serper.dev...")
    print(f"  Target: {ARTICLES_PER_MARKET} articles per market")
    print(f"  API queries needed: {len(markets)}")
    print()

    all_news: dict[str, list[dict]] = {}
    total_articles = 0

    for i, market in enumerate(markets):
        mid = market["id"]
        question = market["question"]
        start, cutoff = compute_search_window(market)

        print(f"[{i+1}/{len(markets)}] {question[:70]}...")
        print(f"    Window: {start.strftime('%Y-%m-%d')} to {cutoff.strftime('%Y-%m-%d')}")

        articles = collect_news_for_market(market)
        all_news[mid] = articles
        total_articles += len(articles)

        print(f"    Found {len(articles)} articles")

        # Rate limit
        if i < len(markets) - 1:
            time.sleep(0.5)

    # Save
    with open(NEWS_INDEX_FILE, "w") as f:
        json.dump(all_news, f, indent=2, default=str)

    # Summary
    counts = [len(arts) for arts in all_news.values()]
    markets_with_news = sum(1 for c in counts if c > 0)
    print(f"\n{'='*60}")
    print(f"Done! {total_articles} articles for {markets_with_news}/{len(markets)} markets")
    print(f"Markets with 0 articles: {len(markets) - markets_with_news}")
    print(f"Saved to {NEWS_INDEX_FILE}")


if __name__ == "__main__":
    main()
