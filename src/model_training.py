import os
import json
import logging
from pathlib import Path
import yaml
import joblib
import numpy as np
import pandas as pd
import shap
import mlflow
import mlflow.sklearn
from dotenv import load_dotenv
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    fbeta_score,
    precision_score,
    recall_score,
    classification_report
)

from src.preprocessing import ChurnPreprocessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("ModelTraining")


class ChurnModelTrainer:
    def __init__(self, config_path: str = "config/config.yaml"):
        load_dotenv()
        self.config_path = config_path
        self.config = self._load_config(config_path)
        self.prep_cfg = self.config["preprocessing"]
        self.model_cfg = self.config["model_training"]
        self._setup_mlflow()

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    def _setup_mlflow(self) -> None:
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "Customer_Churn_Intelligence")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        logger.info(f"MLflow প্রস্তুত। URI: {tracking_uri}, Experiment: {experiment_name}")

    def train_and_evaluate(self) -> Path:
        processed_dir = Path(self.prep_cfg["processed_data_dir"])
        train_path = processed_dir / self.prep_cfg["train_file"]
        test_path = processed_dir / self.prep_cfg["test_file"]
        target_col = self.prep_cfg["target_column"]

        if not train_path.exists() or not test_path.exists():
            raise FileNotFoundError("train.csv বা test.csv পাওয়া যায়নি। আগে src.preprocessing রান করুন।")

        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        X_train = train_df.drop(columns=[target_col])
        y_train = train_df[target_col]
        X_test = test_df.drop(columns=[target_col])
        y_test = test_df[target_col]

        # ১. Class Imbalance সামলাতে scale_pos_weight হিসাব
        neg_count = int((y_train == 0).sum())
        pos_count = int((y_train == 1).sum())
        scale_pos_weight = round(neg_count / pos_count, 4)
        logger.info(f"Class Distribution -> No Churn: {neg_count}, Churn: {pos_count} | scale_pos_weight: {scale_pos_weight}")

        # ২. Preprocessor এবং XGBClassifier দিয়ে সিঙ্গেল পাইপলাইন তৈরি
        preprocessor_builder = ChurnPreprocessor(self.config_path)
        preprocessor = preprocessor_builder.build_preprocessor()

        xgb_params = dict(self.model_cfg["xgb_params"])
        xgb_params["scale_pos_weight"] = scale_pos_weight

        full_pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", XGBClassifier(**xgb_params))
        ])

        model_dir = Path(self.model_cfg["model_dir"])
        model_dir.mkdir(parents=True, exist_ok=True)
        pipeline_path = model_dir / self.model_cfg["pipeline_name"]
        explainer_path = model_dir / self.model_cfg["explainer_name"]
        feature_names_path = model_dir / self.model_cfg["feature_names_file"]

        with mlflow.start_run(run_name="XGBoost_Churn_XAI_Pipeline"):
            mlflow.log_params(xgb_params)

            logger.info("XGBoost পাইপলাইন ট্রেনিং শুরু হচ্ছে...")
            full_pipeline.fit(X_train, y_train)

            # ৩. প্রেডিকশন ও ইভ্যালুয়েশন মেট্রিকস হিসাব
            y_pred = full_pipeline.predict(X_test)
            y_prob = full_pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "roc_auc": float(roc_auc_score(y_test, y_prob)),
                "pr_auc": float(average_precision_score(y_test, y_prob)),
                "f2_score": float(fbeta_score(y_test, y_pred, beta=2)),
                "precision": float(precision_score(y_test, y_pred)),
                "recall": float(recall_score(y_test, y_pred))
            }

            mlflow.log_metrics(metrics)
            logger.info(f"ইভ্যালুয়েশন মেট্রিকস: {metrics}")
            logger.info("\n" + classification_report(y_test, y_pred))

            # ৪. SHAP TreeExplainer এবং Transformed Feature Names সেভ করা
            fitted_preprocessor = full_pipeline.named_steps["preprocessor"]
            fitted_xgb = full_pipeline.named_steps["classifier"]

            transformed_feature_names = list(fitted_preprocessor.get_feature_names_out())
            clean_feature_names = [
                name.split("__", 1)[1] if "__" in name else name
                for name in transformed_feature_names
            ]

            logger.info("SHAP TreeExplainer তৈরি হচ্ছে...")
            explainer = shap.TreeExplainer(fitted_xgb)

            # ৫. সব আর্টিফ্যাক্ট সেভ ও MLflow-তে লগ করা
            joblib.dump(full_pipeline, pipeline_path)
            joblib.dump(explainer, explainer_path)
            with open(feature_names_path, "w", encoding="utf-8") as f:
                json.dump(clean_feature_names, f, indent=2)

            mlflow.sklearn.log_model(
                sk_model=full_pipeline,
                name="churn_pipeline",
                serialization_format="cloudpickle"
            )
            logger.info(f"পাইপলাইন সেভ হয়েছে: {pipeline_path}")
            logger.info(f"SHAP Explainer সেভ হয়েছে: {explainer_path}")
            logger.info(f"Feature names সেভ হয়েছে: {feature_names_path}")

        return pipeline_path


if __name__ == "__main__":
    trainer = ChurnModelTrainer()
    trainer.train_and_evaluate()