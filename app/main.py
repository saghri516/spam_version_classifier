from fastapi import FastAPI
from app.api.v1.routes import router as v1_router
from app.api.v2.routes import router as v2_router

app = FastAPI(
    title="Spam Classifier API",
    description="API with Versioning and Documentation Example",
    version="2.0.0"
)

# Register Versioned Routes
app.include_router(v1_router, prefix="/api/v1", tags=["v1 - Basic Spam Classifier"])
app.include_router(v2_router, prefix="/api/v2", tags=["v2 - Improved Spam Classifier"])

@app.get("/", tags=["Root"])
def root():
    return {"message": "Welcome to Spam Classifier API. Visit /docs for API documentation."}
