import logging

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


REQUIRED_COLUMNS = [
    "transaction_id",
    "user_id",
    "program_type",
    "region",
    "amount",
    "date",
    "device_id",
    "history_score",
    "time_between_claims",
    "reported_anomalies",
]


def validate_schema(df):
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def add_derived_features(df):
    df = df.copy()
    df["amount_per_history"] = df["amount"] / (df["history_score"] + 1)
    df["claim_velocity"] = 1 / (df["time_between_claims"] + 1)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["claim_month"] = df["date"].dt.month.fillna(0).astype(int)
    df["claim_dayofweek"] = df["date"].dt.dayofweek.fillna(0).astype(int)
    df["is_weekend"] = df["claim_dayofweek"].isin([5, 6]).astype(int)

    df["user_claim_count"] = df.groupby("user_id")["transaction_id"].transform("count")
    df["device_claim_count"] = df.groupby("device_id")["transaction_id"].transform("count")
    df["region_claim_count"] = df.groupby("region")["transaction_id"].transform("count")
    df["user_claim_frequency"] = df["user_claim_count"] / (df["history_score"] + 1)

    df["user_program_diversity"] = (
        df.groupby("user_id")["program_type"].transform("nunique")
    )
    df["device_user_count"] = df.groupby("device_id")["user_id"].transform("nunique")
    df["user_region_diversity"] = (
        df.groupby("user_id")["region"].transform("nunique")
    )

    df = df.sort_values(["user_id", "date"])
    df["user_amount_mean"] = df.groupby("user_id")["amount"].transform("mean")
    df["user_amount_std"] = df.groupby("user_id")["amount"].transform("std").fillna(0.0)
    df["amount_zscore_user"] = (df["amount"] - df["user_amount_mean"]) / (
        df["user_amount_std"] + 1e-6
    )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.set_index("date")
    df["user_claims_7d"] = (
        df.groupby("user_id")["transaction_id"]
        .rolling("7D")
        .count()
        .reset_index(level=0, drop=True)
    )
    df["user_claims_30d"] = (
        df.groupby("user_id")["transaction_id"]
        .rolling("30D")
        .count()
        .reset_index(level=0, drop=True)
    )
    df["user_amount_7d_mean"] = (
        df.groupby("user_id")["amount"]
        .rolling("7D")
        .mean()
        .reset_index(level=0, drop=True)
        .fillna(0.0)
    )
    df["user_amount_30d_mean"] = (
        df.groupby("user_id")["amount"]
        .rolling("30D")
        .mean()
        .reset_index(level=0, drop=True)
        .fillna(0.0)
    )
    df = df.reset_index()

    return df


def build_preprocessor(categorical_cols, numeric_cols):
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical_transformer, categorical_cols),
            ("numeric", numeric_transformer, numeric_cols),
        ]
    )
    return preprocessor


def preprocess_dataframe(df):
    validate_schema(df)

    df = add_derived_features(df)

    categorical_cols = ["program_type", "region", "device_id"]
    numeric_cols = [
        "amount",
        "history_score",
        "time_between_claims",
        "reported_anomalies",
        "amount_per_history",
        "claim_velocity",
        "claim_month",
        "claim_dayofweek",
        "is_weekend",
        "user_claim_count",
        "device_claim_count",
        "region_claim_count",
        "user_claim_frequency",
        "user_program_diversity",
        "device_user_count",
        "user_region_diversity",
        "amount_zscore_user",
        "user_claims_7d",
        "user_claims_30d",
        "user_amount_7d_mean",
        "user_amount_30d_mean",
    ]

    preprocessor = build_preprocessor(categorical_cols, numeric_cols)

    try:
        features = preprocessor.fit_transform(df)
    except Exception as exc:
        logging.exception("Failed to preprocess data")
        raise exc

    return df, features, preprocessor, categorical_cols, numeric_cols
