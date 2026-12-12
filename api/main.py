import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from api.schemas import CustomerChurnInput, ChurnPredictionResponse
from src.inference_service import ChurnInferenceService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("ChurnAPI")

services = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("FastAPI সার্ভার চালু হচ্ছে, Churn Inference Service লোড করা হচ্ছে...")
    services["churn_engine"] = ChurnInferenceService()
    yield
    services.clear()
    logger.info("সার্ভার বন্ধ হচ্ছে, মেমোরি রিলিজ করা হয়েছে।")


app = FastAPI(
    title="Enterprise Customer Churn & Retention Intelligence API",
    description="XGBoost + SHAP Explainable AI ভিত্তিক রিয়েল-টাইম কাস্টমার রিটেনশন মাইক্রোসার্ভিস",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health", tags=["Monitoring"])
def health_check():
    engine_ready = "churn_engine" in services and services["churn_engine"].pipeline is not None
    return {
        "status": "healthy" if engine_ready else "degraded",
        "model_loaded": engine_ready
    }


@app.post("/predict", response_model=ChurnPredictionResponse, tags=["Prediction & XAI"])
def predict_customer_churn(customer: CustomerChurnInput):
    if "churn_engine" not in services:
        raise HTTPException(status_code=503, detail="ইনফারেন্স ইঞ্জিন এখনো প্রস্তুত নয়।")

    start_time = time.perf_counter()
    try:
        customer_dict = customer.model_dump()
        result = services["churn_engine"].predict_and_explain(customer_dict)
        latency_ms = round((time.perf_counter() - start_time) * 1000, 3)

        return ChurnPredictionResponse(
            will_churn=result["will_churn"],
            churn_probability=result["churn_probability"],
            risk_tier=result["risk_tier"],
            top_shap_drivers=result["top_shap_drivers"],
            recommended_actions=result["recommended_actions"],
            latency_ms=latency_ms
        )
    except Exception as e:
        logger.error(f"প্রেডিকশনের সময় ত্রুটি: {e}")
        raise HTTPException(status_code=500, detail=f"ইন্টারনাল সার্ভার এরর: {str(e)}")