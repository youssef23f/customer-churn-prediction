import pandas as pd
from config import TARGET

NO_INTERNET_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning shared by training and the app (no target, no encoding)."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df[NO_INTERNET_COLS] = df[NO_INTERNET_COLS].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")
    return df


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop(columns=["customerID"])
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    return clean_features(df)


def split_xy(df: pd.DataFrame):
    return df.drop(columns=[TARGET]), df[TARGET]