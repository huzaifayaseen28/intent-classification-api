from fastapi import APIRouter, HTTPException
from .models import Query, BatchQuery
import joblib
import numpy as np

router = APIRouter()

# Load only the basic models (without fastText for now)
try:
    model = joblib.load("ml/intent_model.pkl")
    vectorizer = joblib.load("ml/vectorizer.pkl")
    print("Models loaded successfully!")
except Exception as e:
    raise RuntimeError(f"Error loading model: {e}")

CONF_THRESHOLD = 0.7

def classify_text_simple(text: str):
    """Simplified classification using only TF-IDF"""
    tfidf_vec = vectorizer.transform([text])
    pred = model.predict(tfidf_vec)[0]
    conf = max(model.predict_proba(tfidf_vec)[0])
    if conf < CONF_THRESHOLD:
        return {"intent": "uncertain", "confidence": float(conf)}
    return {"intent": int(pred), "confidence": float(conf)}

@router.get("/health")
def health():
    return {"status": "ok"}

@router.post("/classify")
def classify(query: Query):
    return classify_text_simple(query.text)