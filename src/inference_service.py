import json
import logging
from pathlib import Path
import yaml
import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import ChurnFeatureEngineer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("InferenceService")


class ChurnInferenceService:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.prep_cfg = self.config["preprocessing"]
        self.model_cfg = self.config["model_training"]

        model_dir = Path(self.model_cfg["model_dir"])
        self.pipeline_path = model_dir / self.model_cfg["pipeline_name"]
        self.explainer_path = model_dir / self.model_cfg["explainer_name"]
        self.feature_names_path = model_dir / self.model_cfg["feature_names_file"]

        self.pipeline = None
        self.explainer = None
        self.feature_names = []
        self._load_artifacts()

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    def _load_artifacts(self) -> None:
        if not self.pipeline_path.exists() or not self.explainer_path.exists():
            raise FileNotFoundError(
                "মডেল পাইপলাইন বা SHAP explainer পাওয়া যায়নি। আগে python -m src.model_training রান করুন।"
            )

        logger.info("মডেল পাইপলাইন এবং SHAP Explainer লোড হচ্ছে...")
        self.pipeline = joblib.load(self.pipeline_path)
        self.explainer = joblib.load(self.explainer_path)
        with open(self.feature_names_path, "r", encoding="utf-8") as f:
            self.feature_names = json.load(f)
        logger.info("সব আর্টিফ্যাক্ট সফলভাবে মেমোরিতে লোড হয়েছে।")

    @staticmethod
    def _classify_risk_tier(probability: float) -> str:
        if probability >= 0.70:
            return "HIGH"
        elif probability >= 0.40:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _generate_retention_actions(customer_data: dict, risk_tier: str, top_drivers: list[dict]) -> list[str]:
        if risk_tier == "LOW":
            return ["গ্রাহক বর্তমানে সন্তুষ্ট আছেন। নিয়মিত লয়্যালটি আপডেট বজায় রাখুন।"]

        actions = []
        driver_names = " ".join([d["feature"] for d in top_drivers])

        if customer_data.get("Contract") == "Month-to-month" or "Contract_Month-to-month" in driver_names:
            actions.append("১ বা ২ বছরের বার্ষিক কন্ট্রাক্টে আপগ্রেড করলে প্রথম ৩ মাস ২০% বিল ডিসকাউন্ট অফার করুন।")

        if customer_data.get("TechSupport") == "No" and customer_data.get("InternetService") != "No":
            actions.append("পরবর্তী ২ মাসের জন্য বিনামূল্যে Priority TechSupport এবং OnlineSecurity অ্যাড-অন চালু করে দিন।")

        if float(customer_data.get("MonthlyCharges", 0)) > 80.0 or "MonthlyCharges" in driver_names:
            actions.append("কাস্টমারের ব্যবহারের প্যাটার্ন অনুযায়ী একটি সাশ্রয়ী বান্ডেল প্ল্যানের প্রস্তাব দিন।")

        if int(customer_data.get("tenure", 0)) <= 6:
            actions.append("নতুন গ্রাহক হিসেবে একজন ডেডিকেটেড অনবোর্ডিং স্পেশালিস্টের মাধ্যমে ফলো-আপ কল করুন।")

        if not actions:
            actions.append("পার্সোনালাইজড রিটেনশন ভাউচার ও ফিডব্যাক কলের ব্যবস্থা করুন।")

        return actions

    def predict_and_explain(self, customer_data: dict) -> dict:
        # ১. র ইনপুটকে DataFrame-এ রূপান্তর ও ফিচার ইঞ্জিনিয়ারিং প্রয়োগ
        raw_df = pd.DataFrame([customer_data])
        engineered_df = ChurnFeatureEngineer.clean_and_engineer(raw_df)

        all_features = self.prep_cfg["numeric_features"] + self.prep_cfg["categorical_features"]
        input_features = engineered_df[all_features]

        # ২. প্রেডিকশন ও প্রোবাবিলিটি নির্ণয়
        churn_prob = float(self.pipeline.predict_proba(input_features)[0][1])
        will_churn = bool(churn_prob >= 0.50)
        risk_tier = self._classify_risk_tier(churn_prob)

        # ৩. SHAP ভ্যালু হিসাব (Transformed ফিচারের ওপর)
        preprocessor = self.pipeline.named_steps["preprocessor"]
        transformed_X = preprocessor.transform(input_features)
        shap_values = self.explainer.shap_values(transformed_X)

        # XGBoost ভার্সন ভেদে shap_values 2D বা 3D হতে পারে
        if isinstance(shap_values, list):
            row_shap = np.array(shap_values[1])[0]
        elif len(np.array(shap_values).shape) == 3:
            row_shap = np.array(shap_values)[0, :, 1]
        else:
            row_shap = np.array(shap_values)[0]

        # শীর্ষ ৫টি প্রভাবশালী ফিচার বাছাই (Absolute SHAP মান অনুযায়ী)
        feature_impacts = []
        for feat_name, shap_val in zip(self.feature_names, row_shap):
            feature_impacts.append({
                "feature": feat_name,
                "shap_value": round(float(shap_val), 4),
                "impact_direction": "Increases Churn Risk" if shap_val > 0 else "Reduces Churn Risk"
            })

        feature_impacts.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        top_drivers = feature_impacts[:5]

        # ৪. কাস্টমাইজড রিটেনশন অ্যাকশন তৈরি
        recommended_actions = self._generate_retention_actions(customer_data, risk_tier, top_drivers)

        return {
            "will_churn": will_churn,
            "churn_probability": round(churn_prob, 4),
            "risk_tier": risk_tier,
            "top_shap_drivers": top_drivers,
            "recommended_actions": recommended_actions
        }


if __name__ == "__main__":
    # কুইক লোকাল স্যানিটি টেস্ট
    service = ChurnInferenceService()
    sample_customer = {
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
    output = service.predict_and_explain(sample_customer)
    print(json.dumps(output, indent=2, ensure_ascii=False))