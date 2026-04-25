from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "rating"

NUMERIC_FEATURES = [
    "price",
    "feedbacks",
    "discount_amount",
    "discount_percent",
    "log_price",
    "name_length",
]

CATEGORICAL_FEATURES = ["brand", "category"]

DROP_COLUMNS = [
    "nm_id",
    "product_url",
    "name",
    "price_before_discount",
    "has_brand",
]


def load_processed(
    path: str | Path = "data/processed/wb_products_processed.csv",
) -> pd.DataFrame:
    return pd.read_csv(path)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    drop = [c for c in DROP_COLUMNS if c in df.columns]
    X = df.drop(columns=[TARGET] + drop)
    y = df[TARGET]
    return X, y


def make_splits(
    X: pd.DataFrame,
    y: pd.Series,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    relative_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=relative_val, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_pipeline(model: Any, max_categories: int = 30) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(
                    max_categories=max_categories,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": round(mean_absolute_error(y_true, y_pred), 4),
        "RMSE": round(mean_squared_error(y_true, y_pred) ** 0.5, 4),
        "R2": round(r2_score(y_true, y_pred), 4),
    }


def run_experiment(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    pipeline.fit(X_train, y_train)
    val_m = compute_metrics(y_val, pipeline.predict(X_val))
    test_m = compute_metrics(y_test, pipeline.predict(X_test))
    print(
        f"{name:<40} | Val MAE={val_m['MAE']:.4f} | "
        f"Test MAE={test_m['MAE']:.4f} | R2={test_m['R2']:.4f}"
    )
    return {"name": name, "val": val_m, "test": test_m, "pipeline": pipeline}


def save_model(
    pipeline: Pipeline,
    path: str | Path = "models/final_model.joblib",
) -> None:
    save_path = Path(path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, save_path)
    print(f"Model saved → {save_path}")


def load_model(path: str | Path = "models/final_model.joblib") -> Pipeline:
    return joblib.load(path)
