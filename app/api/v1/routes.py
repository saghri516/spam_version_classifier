from fastapi import APIRouter
from app.models.schema import EmailRequest, PredictionResponse
import joblib
import os

router = APIRouter()

# ✅ Load Model and Vectorizer
MODEL_PATH = os.path.join(os.path.dirname(__file__), "../../../model/spam_model.joblib")
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), "../../../model/vectorizer.joblib")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

@router.post("/predict", response_model=PredictionResponse)
def predict_spam(request: EmailRequest):
    # ✅ Real prediction using your model
    transformed_text = vectorizer.transform([request.text])
    prediction = model.predict(transformed_text)[0]
    confidence = max(model.predict_proba(transformed_text)[0])

    return PredictionResponse(prediction=prediction, confidence=float(confidence))
