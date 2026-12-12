# 📊 Enterprise Customer Churn & Retention Intelligence System

An end-to-end, modular machine learning microservice and interactive analytics dashboard built to predict customer churn, explain individual risk drivers using **SHAP Explainable AI (XAI)**, and recommend targeted retention strategies.

---

## 🏗️ System Architecture

```text
Kaggle API ──▶ Data Ingestion ──▶ Shared Feature Engineering ──▶ Scikit-Learn Pipeline
                                                                          │
                                                        ┌─────────────────┴─────────────────┐
                                                        ▼                                   ▼
                                               XGBoost Classifier                  MLflow Tracking
                                              (PR-AUC / F2-Score)                (SQLite Backend)
                                                        │
                                                        ▼
                                            Saved Pipeline & SHAP Explainer
                                                        │
                            ┌───────────────────────────┴───────────────────────────┐
                            ▼                                                       ▼
              FastAPI Microservice (/predict)                        Streamlit + Plotly Dashboard
            (Pydantic Validation + Latency Logs)                   (Risk Gauge + SHAP Attribution)