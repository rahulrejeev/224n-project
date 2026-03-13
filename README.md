# Betting on Reasoning: Predicting Forecast Reliability in Prediction Markets

Stanford CS224N Final Project (Spring 2026)

This project investigates two questions about LLM forecasting on prediction markets:
1. Does retrieval-augmented generation (RAG) and chain-of-thought (CoT) reasoning improve LLM forecasting accuracy on real-world Polymarket questions?
2. Can we predict whether an LLM forecast will be accurate by analyzing the reasoning trace alone, without knowing the outcome?

We collect 100 resolved binary markets from Polymarket (balanced: 50 YES / 50 NO across 5 categories), run 5 forecasting strategies through Gemini 2.0 Flash, and train classifiers on the resulting reasoning traces.

## Project Structure

```
224n-project/
├── README.md
├── make_figures.py                # Generates result figures
├── figures/                       # Generated figures (PDF + PNG)
│
└── v2/                            # All code and data
    ├── data/
    │   ├── collect_markets.py     # Step 1: Fetch resolved markets from Polymarket API
    │   ├── collect_news.py        # Step 2: Fetch news articles via Serper.dev API
    │   ├── trim_markets.py        # Step 3: Trim to 10 YES + 10 NO per category
    │   ├── raw/
    │   │   ├── markets.json       # 100 balanced markets
    │   │   └── news/
    │   │       └── all_news.json  # News articles indexed by market ID
    │   └── results/               # All experiment outputs
    │       ├── direct_no_rag.json
    │       ├── cot_no_rag.json
    │       ├── direct_rag.json
    │       ├── cot_rag.json
    │       ├── self_consistency_rag.json
    │       ├── self_consistency_samples.json
    │       └── classifier/
    │           ├── summary.json
    │           ├── predictions.json
    │           ├── feature_importances.json
    │           ├── embedding_summary.json
    │           └── embedding_predictions.json
    │
    ├── strats/                    # Forecasting strategies
    │   ├── common.py              # Shared utilities (Gemini client, data loading, parsing)
    │   ├── direct_no_rag.py       # Direct prompting, no context
    │   ├── cot_no_rag.py          # Chain-of-thought, no context
    │   ├── direct_rag.py          # Direct prompting + news context
    │   ├── cot_rag.py             # Chain-of-thought + news context
    │   └── self_consistency_rag.py # 5x CoT sampling + averaging
    │
    ├── logistic_reg.py            # Feature-based reliability classifier (19 features)
    ├── embedding_classifier.py    # Sentence-embedding reliability classifier
    └── evaluate_all.py            # Compares all strategies and classifiers
```

## How to Reproduce

### Prerequisites

- Python 3.10+
- Google Cloud project with Vertex AI enabled (for Gemini API access)
- Serper.dev API key (for news retrieval)

### Setup

```bash
cd v2
python -m venv venv
source venv/bin/activate
pip install requests google-cloud-aiplatform scikit-learn numpy sentence-transformers matplotlib seaborn
```

Set your GCP project in `strats/common.py` or via environment variable:
```bash
export GCP_PROJECT="your-project-id"
```

Set your Serper API key in `data/collect_news.py`.

### Step 1: Collect Data

```bash
# Fetch ~150 resolved markets from Polymarket (over-collects for trimming)
python data/collect_markets.py

# Fetch news articles for each market
python data/collect_news.py

# Trim to exactly 10 YES + 10 NO per category (keeps only markets with news)
python data/trim_markets.py
```

### Step 2: Run Forecasting Strategies

Run each strategy one at a time (each makes 100 Gemini API calls, except self-consistency which makes 500):

```bash
python -m strats.direct_no_rag
python -m strats.cot_no_rag
python -m strats.direct_rag
python -m strats.cot_rag
python -m strats.self_consistency_rag
```

Results are saved to `data/results/`.

### Step 3: Run Classifiers

Both classifiers operate on the CoT+RAG reasoning traces:

```bash
# Feature-based logistic regression (19 hand-crafted linguistic features)
python logistic_reg.py

# Sentence-embedding logistic regression (all-MiniLM-L6-v2)
python embedding_classifier.py
```

### Step 4: Evaluate

```bash
python evaluate_all.py
```

This prints comparison tables for all strategies and classifiers.

### Step 5: Generate Figures

```bash
cd ..
python make_figures.py
```

Outputs PDF and PNG figures to `figures/`.

## Key Results

| Strategy | Brier Score | vs. Naive |
|---|---|---|
| Naive (p=0.5) | 0.250 | -- |
| Direct (no RAG) | 0.297 | +19% |
| CoT (no RAG) | 0.287 | +15% |
| **Direct + RAG** | **0.171** | **-32%** |
| CoT + RAG | 0.176 | -30% |
| Self-Consistency + RAG | 0.177 | -29% |

| Classifier | Accuracy | AUC-ROC |
|---|---|---|
| Feature-based LogReg | 0.660 | 0.600 |
| Embedding LogReg | 0.540 | 0.476 |

RAG is the dominant factor. The feature-based classifier outperforms embeddings, with probability extremity and question count as the strongest predictive features.
