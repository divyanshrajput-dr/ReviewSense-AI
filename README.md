# ReviewSense AI — React + FastAPI NLP Prototype

A working academic prototype that analyzes customer reviews with **VADER**, extracts mentions of predefined product features, and uses **TF-IDF + cosine similarity** to choose representative positive/negative review excerpts. The frontend is React + Vite with Recharts; the backend is Python FastAPI.

## Prerequisites
- Python 3.10+ (3.11 or 3.12 recommended)
- Node.js 18+ and npm

## Start backend (Terminal 1)

```bash
cd backend
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

API documentation: http://localhost:8000/docs

## Start frontend (Terminal 2)

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**. The dashboard automatically loads 24 sample reviews. Use **Upload CSV** for your own file, or scroll down to **Try your own reviews**. The CSV must be UTF-8 and have a column named `review`, `reviews`, `text`, or `comment` (case-insensitive). Other columns are ignored. The demo dataset is `data/sample_reviews.csv`.

## Tests

```bash
cd backend
python -m pytest -q
```

Frontend production compilation:

```bash
cd frontend
npm run build
```

## Live demonstration (3–5 minutes)
1. Start both servers; open the dashboard and show sample dataset metrics.
2. Explain VADER sentiment labels and thresholds (compound >= 0.05 positive, <= -0.05 negative).
3. Show frequently mentioned features and sentiment counts.
4. Show extractive positive/negative summaries selected using TF-IDF centrality.
5. Open **All reviews** and filter by sentiment.
6. Upload `data/sample_reviews.csv`, paste new reviews, and export CSV/report.
7. Open **How it works** to explain the pipeline and limitations.

## Architecture

```text
CSV / text input
      |
FastAPI validation and parsing
      |
Text normalization
      |
      +----> VADER compound score ---> review sentiment
      |
      +----> keyword dictionary ----> feature mentions
      |
      +----> TF-IDF + cosine -------> representative excerpts
      |
Structured JSON API response
      |
React dashboard / charts / exports
```

## Endpoints
- `GET /api/health` — readiness
- `GET /api/sample` — analyze bundled CSV
- `POST /api/analyze` — JSON: `{"reviews": ["Great battery", "Bad camera"]}`
- `POST /api/upload` — multipart CSV under `file`

## Important academic limitations
- **VADER is a pretrained lexicon/rule-based sentiment analyzer, not a fine-tuned neural model.**
- Feature counts are **keyword matches**, not trained aspect extraction. Feature sentiment totals use **whole-review labels**, so a mixed review ("battery great, camera bad") cannot be correctly assigned opposite sentiments to those two aspects.
- TF-IDF selects **verbatim review excerpts**; it does not generate new abstractive text.
- Sarcasm, context, typos, multilingual input and ambiguous phrases can lead to errors.
- Charts and percentages describe the uploaded data, not validated model accuracy. A true accuracy claim requires a labeled held-out dataset and evaluation.

## Suggested evaluation
Use a separate human-labeled set of at least 100–200 reviews. Report accuracy, macro-F1, per-class precision/recall and confusion matrix; compare against a simple keyword baseline. For feature detection, label feature mentions and report precision/recall/F1. Do not claim measured improvements without running those experiments.

## Troubleshooting
- Browser shows a network error: make sure FastAPI is running on port 8000 and Vite on 5173.
- `ModuleNotFoundError`: activate the backend virtual environment and install requirements.
- `npm` not found: install Node.js 18+.
- CSV error: ensure UTF-8 encoding and a `review` header.
