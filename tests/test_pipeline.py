import pandas as pd
from fastapi.testclient import TestClient
from src.feature_engineering import ChurnFeatureEngineer
from api.main import app


def test_feature_engineering_logic():
    sample_df = pd.DataFrame([{
        "tenure": 0,
        "MonthlyCharges": 75.0,
        "TotalCharges": " ",
        "SeniorCitizen": 1,
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "Yes",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No"
    }])
    result = ChurnFeatureEngineer.clean_and_engineer(sample_df)

    assert result["TotalCharges"].iloc[0] == 0.0
    assert result["SeniorCitizen"].iloc[0] == "Yes"
    assert result["AvgMonthlySpend"].iloc[0] == 75.0
    assert result["ServiceCount"].iloc[0] == 2


def test_api_health_and_prediction():
    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["model_loaded"] is True

        payload = {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 2,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 85.5,
            "TotalCharges": 171.0
        }
        pred_res = client.post("/predict", json=payload)
        assert pred_res.status_code == 200
        body = pred_res.json()

        assert "churn_probability" in body
        assert body["risk_tier"] in ["LOW", "MEDIUM", "HIGH"]
        assert len(body["top_shap_drivers"]) == 5
        assert len(body["recommended_actions"]) >= 1