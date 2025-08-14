from fastapi import FastAPI
from .endpoints import router  # Use simplified version

app = FastAPI(
    title="Intent Classification API",
    description="API for classifying user intents using TF-IDF + Logistic Regression model",
    version="1.0.0"
)

# Include routes without /api prefix for easier testing
app.include_router(router)