import os
import shutil
import logging
from pathlib import Path
import yaml
import pandas as pd
import kagglehub
from dotenv import load_dotenv

# লগিং কনফিগারেশন
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("DataIngestion")


class DataIngestion:
    def __init__(self, config_path: str = "config/config.yaml"):
        load_dotenv()
        self.config = self._load_config(config_path)
        self.ingestion_cfg = self.config["data_ingestion"]
        self.prep_cfg = self.config["preprocessing"]
        self._check_credentials()

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    def _check_credentials(self) -> None:
        username = os.getenv("KAGGLE_USERNAME")
        key = os.getenv("KAGGLE_KEY")
        if not username or not key or username == "your_kaggle_username":
            logger.warning(
                "KAGGLE_USERNAME বা KAGGLE_KEY .env ফাইলে সেট করা নেই। "
                "পাবলিক ডেটাসেট হিসেবে kagglehub সরাসরি ডাউনলোডের চেষ্টা করবে।"
            )

    def _validate_schema(self, file_path: Path) -> None:
        """ডাউনলোড করা CSV ফাইলে প্রয়োজনীয় টার্গেট ও মূল কলাম আছে কি না তা যাচাই করে"""
        df = pd.read_csv(file_path, nrows=5)
        target_col = self.prep_cfg["target_column"]
        id_col = self.prep_cfg["id_column"]

        required_cols = {target_col, id_col, "tenure", "MonthlyCharges", "TotalCharges", "Contract"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"ডেটাসেটে প্রয়োজনীয় কলাম অনুপস্থিত: {missing_cols}")
        logger.info("ডেটাসেট স্কিমা ভ্যালিডেশন সফল হয়েছে।")

    def run_ingestion(self) -> Path:
        dataset_handle = self.ingestion_cfg["dataset_handle"]
        raw_dir = Path(self.ingestion_cfg["raw_data_dir"])
        raw_file_name = self.ingestion_cfg["raw_file_name"]
        destination_path = raw_dir / raw_file_name

        if destination_path.exists():
            logger.info(f"ডেটাসেট ইতিমধ্যে বিদ্যমান: {destination_path}")
            self._validate_schema(destination_path)
            return destination_path

        try:
            logger.info(f"Kaggle থেকে ডেটাসেট ডাউনলোড হচ্ছে: {dataset_handle}...")
            downloaded_dir = Path(kagglehub.dataset_download(dataset_handle))
            source_file = downloaded_dir / raw_file_name

            if not source_file.exists():
                csv_files = list(downloaded_dir.glob("*.csv"))
                if not csv_files:
                    raise FileNotFoundError(f"{downloaded_dir}-এ কোনো CSV ফাইল পাওয়া যায়নি।")
                source_file = csv_files[0]

            raw_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, destination_path)
            logger.info(f"ডেটাসেট সফলভাবে সেভ করা হয়েছে: {destination_path}")

            self._validate_schema(destination_path)
            return destination_path

        except Exception as e:
            logger.error(f"ডেটা ইনজেশনের সময় ত্রুটি ঘটেছে: {e}")
            raise


if __name__ == "__main__":
    ingestion = DataIngestion()
    saved_path = ingestion.run_ingestion()
    df_preview = pd.read_csv(saved_path)
    logger.info(f"মোট সারি (Rows): {df_preview.shape[0]}, মোট কলাম (Columns): {df_preview.shape[1]}")