import io
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from analyzer import analyze_reviews, feature_hits
from main import app

client = TestClient(app)

def test_sentiment_and_features():
    data = analyze_reviews(['The battery is amazing and lasts forever!', 'The camera is terrible and blurry.', 'The package arrived today.'])
    assert data['total'] == 3
    assert data['sentiment']['Positive']['count'] >= 1
    assert data['sentiment']['Negative']['count'] >= 1
    assert {'Battery', 'Camera'}.issubset({x['feature'] for x in data['features']})

def test_word_boundaries():
    assert 'Price' not in feature_hits('priceless')

def test_empty():
    try:
        analyze_reviews([' ', ''])
        assert False
    except ValueError:
        pass

def test_health_and_sample():
    assert client.get('/api/health').json()['status'] == 'ok'
    assert client.get('/api/sample').json()['total'] > 0

def test_post_reviews():
    r = client.post('/api/analyze', json={'reviews': ['Great battery!', 'Awful camera.']})
    assert r.status_code == 200
    assert r.json()['total'] == 2

def test_csv_upload():
    csv_content = b'review,rating\n"Great camera!",5\n"Terrible battery",1\n'
    r = client.post('/api/upload', files={'file': ('reviews.csv', io.BytesIO(csv_content), 'text/csv')})
    assert r.status_code == 200
    assert r.json()['total'] == 2

def test_csv_validation():
    r = client.post('/api/upload', files={'file': ('reviews.csv', b'unknown\nfoo\n', 'text/csv')})
    assert r.status_code == 400
