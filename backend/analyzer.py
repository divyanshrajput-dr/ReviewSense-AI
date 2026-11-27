import re
from pathlib import Path
from functools import lru_cache
import joblib
from collections import Counter
from typing import List, Dict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

VADER = SentimentIntensityAnalyzer()
FEATURES = {
    'Battery': ['battery', 'charge', 'charging', 'power backup'],
    'Camera': ['camera', 'photo', 'picture', 'selfie', 'photography'],
    'Display': ['display', 'screen', 'brightness', 'resolution'],
    'Price': ['price', 'cost', 'expensive', 'affordable', 'value for money', 'budget'],
    'Performance': ['performance', 'speed', 'fast', 'slow', 'lag', 'processor'],
    'Design': ['design', 'build', 'weight', 'looks', 'appearance'],
    'Delivery': ['delivery', 'shipping', 'packaging', 'arrived'],
    'Sound': ['sound', 'speaker', 'audio', 'volume'],
}

def normalize_review(text: str) -> str:
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]*>', ' ', str(text))).strip()

def feature_hits(text: str) -> List[str]:
    low = text.lower()
    return [name for name, words in FEATURES.items() if any(re.search(r'(?<!\w)' + re.escape(w) + r'(?!\w)', low) for w in words)]

def representative_texts(items: List[Dict], limit: int = 3) -> List[str]:
    if not items:
        return []
    texts = [r['review'] for r in items]
    if len(texts) <= limit:
        return texts
    try:
        vectors = TfidfVectorizer(stop_words='english', ngram_range=(1, 2)).fit_transform(texts)
        similarities = cosine_similarity(vectors)
        centrality = similarities.mean(axis=1)
        ranked = sorted(range(len(texts)), key=lambda i: (-centrality[i], i))
        return [texts[i] for i in ranked[:limit]]
    except ValueError:
        return texts[:limit]

MODEL_FILE = Path(__file__).resolve().parent / 'sentiment_model.joblib'

@lru_cache(maxsize=1)
def get_lr_model():
    if not MODEL_FILE.is_file():
        raise ValueError('Trained model missing. Run evaluation/evaluate_models.py to create backend/sentiment_model.joblib.')
    # Only load a model artifact generated locally by your own trusted training script.
    return joblib.load(MODEL_FILE)

def analyze_reviews(raw_reviews: List[str], model: str = 'vader') -> Dict:
    reviews = [normalize_review(r) for r in raw_reviews]
    reviews = [r for r in reviews if r]
    if not reviews:
        raise ValueError('Please provide at least one non-empty review.')
    if len(reviews) > 5000:
        raise ValueError('Maximum 5,000 reviews per request.')
    if model not in ('vader', 'logistic_regression'):
        raise ValueError('model must be vader or logistic_regression')
    predictions = None
    confidence = None
    if model == 'logistic_regression':
        clf = get_lr_model()
        predictions = clf.predict(reviews)
        probabilities = clf.predict_proba(reviews)
        confidence = probabilities.max(axis=1)
    results = []
    for i, review in enumerate(reviews, 1):
        if model == 'vader':
            score = round(VADER.polarity_scores(review)['compound'], 4)
            sentiment = 'Positive' if score >= 0.05 else 'Negative' if score <= -0.05 else 'Neutral'
        else:
            sentiment = str(predictions[i - 1]).capitalize()
            score = round(float(confidence[i - 1]), 4)
        results.append({'id': i, 'review': review, 'sentiment': sentiment, 'score': score, 'features': feature_hits(review)})
    counts = Counter(r['sentiment'] for r in results)
    feature_counts = Counter(f for r in results for f in r['features'])
    feature_summary = []
    for name, count in sorted(feature_counts.items(), key=lambda x: (-x[1], x[0])):
        subset = [r for r in results if name in r['features']]
        by_sentiment = Counter(r['sentiment'] for r in subset)
        feature_summary.append({'feature': name, 'mentions': count, 'positive': by_sentiment['Positive'], 'negative': by_sentiment['Negative'], 'neutral': by_sentiment['Neutral']})
    positive = representative_texts([r for r in results if r['sentiment'] == 'Positive'])
    negative = representative_texts([r for r in results if r['sentiment'] == 'Negative'])
    neutral = representative_texts([r for r in results if r['sentiment'] == 'Neutral'], 2)
    n = len(results)
    return {
        'total': n,
        'model': model,
        'score_description': 'VADER compound sentiment (-1 to +1)' if model == 'vader' else 'Predicted-class probability (0 to 1)',
        'sentiment': {label: {'count': counts[label], 'percentage': round(counts[label] * 100 / n, 1)} for label in ('Positive', 'Negative', 'Neutral')},
        'features': feature_summary,
        'summary': {'positive': positive, 'negative': negative, 'neutral': neutral},
        'reviews': results,
        'methodology': ('VADER lexicon/rules' if model == 'vader' else 'TF-IDF + trained Logistic Regression') + ' sentiment per review; keyword-based feature mentions; TF-IDF cosine similarity selects representative review excerpts. Feature sentiment counts inherit review-level labels.'
    }
