import logging
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("FeatureEngineering")

SERVICE_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]


class ChurnFeatureEngineer:
    """ট্রেনিং এবং লাইভ API ইনফারেন্স—উভয় ক্ষেত্রেই অভিন্ন ফিচার ইঞ্জিনিয়ারিং প্রয়োগ করে।"""

    @staticmethod
    def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()

        # ১. TotalCharges-এর ফাঁকা স্পেস (" ") হ্যান্ডেল করে নিউমেরিকে রূপান্তর
        if "TotalCharges" in data.columns:
            data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
            data["TotalCharges"] = data["TotalCharges"].fillna(0.0)

        # ২. SeniorCitizen যদি 0 বা 1 থাকে তবে "No" / "Yes"-এ রূপান্তর
        if "SeniorCitizen" in data.columns:
            data["SeniorCitizen"] = data["SeniorCitizen"].map(
                lambda x: "Yes" if str(x) in ["1", "Yes"] else "No"
            )

        # ৩. AvgMonthlySpend: কাস্টমারের গড় মাসিক খরচ
        data["AvgMonthlySpend"] = np.where(
            data["tenure"] > 0,
            data["TotalCharges"] / data["tenure"],
            data["MonthlyCharges"]
        )

        # ৪. ChargeRatio: বর্তমান মাসিক বিল গড় বিলের তুলনায় কত গুণ
        data["ChargeRatio"] = data["MonthlyCharges"] / (data["AvgMonthlySpend"] + 1e-5)

        # ৫. ServiceCount: মোট কয়টি অ্যাড-অন সার্ভিস চালু আছে
        service_flags = pd.DataFrame(index=data.index)
        for col in SERVICE_COLUMNS:
            if col in data.columns:
                service_flags[col] = (data[col] == "Yes").astype(int)
        data["ServiceCount"] = service_flags.sum(axis=1)

        return data


if __name__ == "__main__":
    # কুইক স্যানিটি টেস্ট
    sample = pd.DataFrame([{
        "tenure": 2,
        "MonthlyCharges": 95.0,
        "TotalCharges": "190.0",
        "SeniorCitizen": 0,
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes"
    }])
    engineered = ChurnFeatureEngineer.clean_and_engineer(sample)
    print(engineered[["AvgMonthlySpend", "ChargeRatio", "ServiceCount"]])