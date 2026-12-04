"""
data_pipeline.py - ingestion, cleaning and LEAK-FREE splitting.

Problem: Customer churn prediction (Option A).  Binary target `Churn` (Yes=1).
Dataset: IBM Telco Customer Churn (7,043 customers, ~26.5 % churners).
Source : https://github.com/IBM/telco-customer-churn-on-icp4d (also on Kaggle as
         "blastchar/telco-customer-churn").

Leakage rules enforced here
  * `customerID` is an identifier, never a feature.
  * The dataset is a cross-sectional snapshot (no event timestamp), so a
    STRATIFIED split is used (60/20/20 train/val/test, fixed seed).
  * NOTHING is fitted in this module. Imputers/scalers/encoders live inside the
    sklearn Pipeline built in `build_preprocessor()` and are fitted only on the
    training partition by train.py; val/test/inference only call transform().
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "Telco-Customer-Churn.csv")
DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")

ID_COL = "customerID"
TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_NUMERIC = ["SeniorCitizen"]
CATEGORICAL = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
               "InternetService", "OnlineSecurity", "OnlineBackup",
               "DeviceProtection", "TechSupport", "StreamingTV",
               "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
FEATURES = NUMERIC + BINARY_NUMERIC + CATEGORICAL
SEED = 42


@dataclass
class Splits:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray


def fetch(path: str = DATA_PATH) -> str:
    """Download the dataset once if it is not present (automated fetch)."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)
    return path


def load_raw(path: str = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(fetch(path))


def clean(df: pd.DataFrame, dedupe: bool = True) -> pd.DataFrame:
    """Stateless cleaning only (type fixes) - safe to apply before splitting."""
    df = df.copy()
    # TotalCharges is blank for 11 brand-new customers (tenure 0) -> NaN;
    # imputed later inside the fitted pipeline.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", np.nan),
                                       errors="coerce")
    if TARGET in df:
        df[TARGET] = (df[TARGET].astype(str).str.strip() == "Yes").astype(int)
    if dedupe and ID_COL in df:  # training only; batch scoring keeps every row
        df = df.drop_duplicates(subset=[ID_COL])
    return df


def split(df: pd.DataFrame, seed: int = SEED) -> Splits:
    X, y = df[FEATURES], df[TARGET].values
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)  # 0.25*0.8=0.2
    return Splits(X_train, X_val, X_test, y_train, y_val, y_test)


def build_preprocessor() -> ColumnTransformer:
    """Unfitted preprocessing. Fitted ONLY on the training partition."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    binary = Pipeline([("impute", SimpleImputer(strategy="most_frequent"))])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    # unseen categories at inference -> all-zero vector, no crash
                    ("onehot", OneHotEncoder(handle_unknown="ignore",
                                             sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC),
                              ("bin", binary, BINARY_NUMERIC),
                              ("cat", cat, CATEGORICAL)])


def load_splits() -> Splits:
    return split(clean(load_raw()))


if __name__ == "__main__":
    s = load_splits()
    for name, y in [("train", s.y_train), ("val", s.y_val), ("test", s.y_test)]:
        print(f"{name:5s} n={len(y):5d}  churn_rate={y.mean():.3f}")
