"""
Shared utilities for forecasting strategies:
  - Vertex AI Gemini client
  - Data loading (markets + news)
  - Probability parsing from LLM output
  - Reasoning trace extraction
"""

import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
MARKETS_FILE = DATA_DIR / "markets.json"
NEWS_FILE = DATA_DIR / "news" / "all_news.json"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "data" / "results"

# ── Vertex AI config ────────────────────────────────────────────────────────
GCP_PROJECT = os.getenv("GCP_PROJECT", "cs224n-487810")
GCP_LOCATION = os.getenv("GCP_LOCATION", "us-central1")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-001")
TEMPERATURE = 0.3
MAX_TOKENS = 2048

_initialized = False


def init_vertex():
    """Initialize Vertex AI SDK (idempotent)."""
    global _initialized
    if not _initialized:
        vertexai.init(project=GCP_PROJECT, location=GCP_LOCATION)
        _initialized = True


# ── Data loading ─────────────────────────────────────────────────────────────

def load_markets() -> list[dict]:
    with open(MARKETS_FILE) as f:
        return json.load(f)


def load_news() -> dict[str, list[dict]]:
    with open(NEWS_FILE) as f:
        return json.load(f)


def get_context_for_market(market_id: str, news: dict) -> str:
    """Format news articles into a context string for the prompt."""
    articles = news.get(market_id, [])
    if not articles:
        return "No additional context available."
    parts = []
    for i, art in enumerate(articles, 1):
        source = art.get("source", "Unknown")
        title = art.get("title", "")
        snippet = art.get("snippet", "")
        date = art.get("published_at", "")
        header = f"[Source {i}] {source}"
        if date:
            header += f" ({date})"
        parts.append(f"{header}\n{title}\n{snippet}")
    return "\n\n".join(parts)


def ground_truth_from_resolution(resolution: str) -> float:
    """Convert YES/NO resolution to 1.0/0.0."""
    return 1.0 if resolution.upper() == "YES" else 0.0


# ── LLM call ────────────────────────────────────────────────────────────────

def call_gemini(
    system: str,
    user: str,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_TOKENS,
    retries: int = 3,
) -> str:
    """Call Gemini via Vertex AI and return the raw response text."""
    init_vertex()
    model = GenerativeModel(
        MODEL_NAME,
        system_instruction=[system],
    )
    config = GenerationConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
    )

    for attempt in range(retries):
        try:
            response = model.generate_content(user, generation_config=config)
            return response.text.strip()
        except Exception as e:
            if attempt < retries - 1:
                wait = 2 ** (attempt + 1)
                print(f"    Gemini call failed ({e}), retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise


# ── Parsing ──────────────────────────────────────────────────────────────────

def parse_probability(text: str) -> float | None:
    """
    Extract a probability from LLM output.
    Handles: "PROBABILITY: 0.73", "0.73", "73%".
    """
    # "PROBABILITY: X.XX" format
    match = re.search(r"PROBABILITY:\s*([\d.]+)", text, re.IGNORECASE)
    if match:
        val = float(match.group(1))
        if 0 <= val <= 1:
            return val
        if 0 < val <= 100:
            return val / 100
        return None

    # Percentage format
    match = re.search(r"([\d.]+)\s*%", text)
    if match:
        val = float(match.group(1)) / 100
        if 0 <= val <= 1:
            return val
        return None

    # Standalone decimal (search from end of text — final answer is usually last)
    matches = re.findall(r"\b(0\.\d+|1\.0|0|1)\b", text)
    if matches:
        return float(matches[-1])

    return None


def extract_reasoning_trace(text: str) -> str:
    """Extract reasoning (everything before the PROBABILITY: line)."""
    lines = text.strip().split("\n")
    reasoning_lines = []
    for line in lines:
        if re.match(r"^PROBABILITY:", line, re.IGNORECASE):
            break
        reasoning_lines.append(line)
    trace = "\n".join(reasoning_lines).strip()
    return trace if trace else text


# ── Result dataclass ─────────────────────────────────────────────────────────

@dataclass
class ForecastResult:
    market_id: str
    question: str
    category: str
    strategy: str
    probability: float | None
    reasoning_trace: str
    raw_response: str
    ground_truth: float

    def to_dict(self) -> dict:
        return asdict(self)


def save_results(results: list[ForecastResult], filename: str):
    """Save forecast results to JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / filename
    data = [r.to_dict() for r in results]
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Saved {len(results)} results to {out_path}")
