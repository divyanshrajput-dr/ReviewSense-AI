import csv
import io
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from analyzer import analyze_reviews

app = FastAPI(title='ReviewSense AI API', version='1.0.0')
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'], allow_credentials=False, allow_methods=['GET', 'POST'], allow_headers=['*'])
SAMPLE = Path(__file__).resolve().parent.parent / 'data' / 'sample_reviews.csv'

class ReviewsInput(BaseModel):
    reviews: list[str] = Field(min_length=1, max_length=5000)
    model: str = "vader"

def parse_csv(content: bytes):
    if len(content) > 2_000_000:
        raise ValueError('CSV file exceeds 2 MB limit.')
    try:
        text = content.decode('utf-8-sig')
    except UnicodeDecodeError:
        raise ValueError('Upload a UTF-8 encoded CSV file.')
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError('CSV must contain a header and a review column.')
    column = next((c for c in reader.fieldnames if c.strip().lower() in ('review', 'reviews', 'text', 'comment')), None)
    if not column:
        raise ValueError('CSV must contain a review, reviews, text or comment column.')
    rows = []
    for row in reader:
        value = row.get(column)
        if value and value.strip():
            rows.append(value)
        if len(rows) > 5000:
            raise ValueError('Maximum 5,000 reviews per request.')
    return rows

@app.get('/api/health')
def health():
    return {'status': 'ok'}

@app.get('/api/sample')
def sample(model: str = Query(default="vader")):
    try:
        return analyze_reviews(parse_csv(SAMPLE.read_bytes()), model=model)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

@app.post('/api/analyze')
def analyze(payload: ReviewsInput):
    try:
        return analyze_reviews(payload.reviews, model=payload.model)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

@app.post('/api/upload')
async def upload(file: UploadFile = File(...), model: str = Query(default="vader")):
    if not file.filename or not file.filename.lower().endswith('.csv'):
        raise HTTPException(400, 'Upload a .csv file.')
    content = await file.read(2_000_001)
    try:
        return analyze_reviews(parse_csv(content), model=model)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

@app.get('/api/model-metrics')
def model_metrics():
    import json
    path = Path(__file__).resolve().parent.parent / 'evaluation' / 'results' / 'metrics.json'
    if not path.exists():
        raise HTTPException(404, 'Run evaluation/evaluate_models.py first.')
    return json.loads(path.read_text(encoding='utf-8'))
