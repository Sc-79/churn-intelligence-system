import logging
from pathlib import Path
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder

from src.feature_engineering import ChurnFeatureEngineer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("DataPreprocessing")


class ChurnPreprocessor:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.ingestion_cfg = self.config["data_ingestion"]
        self.prep_cfg = self.config["preprocessing"]

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    def build_preprocessor(self) -> ColumnTransformer:
        """Numeric এবং Categorical ফিচারের জন্য একটি পুনর্ব্যবহারযোগ্য ColumnTransformer তৈরি করে।"""
        numeric_features = self.prep_cfg["numeric_features"]
        categorical_features = self.prep_cfg["categorical_features"]

        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_features),
                ("cat", categorical_transformer, categorical_features)
            ],
            remainder="drop"
        )
        return preprocessor

    def run_preprocessing(self) -> tuple[Path, Path]:
        raw_path = Path(self.ingestion_cfg["raw_data_dir"]) / self.ingestion_cfg["raw_file_name"]
        processed_dir = Path(self.prep_cfg["processed_data_dir"])

        if not raw_path.exists():
            raise FileNotFoundError(f"কাঁচা ডেটাসেট পাওয়া যায়নি: {raw_path}")

        logger.info(f"ডেটা লোড হচ্ছে: {raw_path}")
        df = pd.read_csv(raw_path).drop_duplicates()

        # ১. কাস্টমার আইডি বাদ দেওয়া ও টার্গেট কলামকে 0/1-এ রূপান্তর
        id_col = self.prep_cfg["id_column"]
        target_col = self.prep_cfg["target_column"]

        if id_col in df.columns:
            df = df.drop(columns=[id_col])

        df[target_col] = df[target_col].map({"Yes": 1, "No": 0})
        if df[target_col].isna().any():
            raise ValueError(f"টার্গেট কলাম '{target_col}'-এ অপ্রত্যাশিত ভ্যালু পাওয়া গেছে।")

        # ২. ডোমেইন-স্পেসিফিক ফিচার ইঞ্জিনিয়ারিং প্রয়োগ
        df_engineered = ChurnFeatureEngineer.clean_and_engineer(df)

        all_features = self.prep_cfg["numeric_features"] + self.prep_cfg["categorical_features"]
        X = df_engineered[all_features]
        y = df_engineered[target_col]

        # ৩. Stratified Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.prep_cfg["test_size"],
            random_state=self.prep_cfg["random_state"],
            stratify=y
        )

        # ৪. প্রসেসড ডেটাসেট সেভ করা
        processed_dir.mkdir(parents=True, exist_ok=True)
        train_path = processed_dir / self.prep_cfg["train_file"]
        test_path = processed_dir / self.prep_cfg["test_file"]

        pd.concat([X_train, y_train], axis=1).to_csv(train_path, index=False)
        pd.concat([X_test, y_test], axis=1).to_csv(test_path, index=False)

        logger.info(f"প্রিপ্রসেসিং সম্পন্ন। Train শেপ: {X_train.shape}, Test শেপ: {X_test.shape}")
        logger.info(f"ফাইল সেভ হয়েছে: {train_path} এবং {test_path}")

        return train_path, test_path


if __name__ == "__main__":
    processor = ChurnPreprocessor()
    processor.run_preprocessing()