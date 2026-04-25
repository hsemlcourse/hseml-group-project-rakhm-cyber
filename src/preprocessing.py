from __future__ import annotations

import json
from typing import Iterable

import pandas as pd

from src.features import add_basic_features

REQUIRED_COLUMNS = {
    "nm_id",
    "name",
    "brand",
    "category",
    "price",
    "price_before_discount",
    "rating",
    "feedbacks",
}

NUMERIC_COLUMNS = ["price", "price_before_discount", "rating", "feedbacks"]
CATEGORICAL_COLUMNS = ["name", "brand", "category"]


def _parse_breadcrumbs(value: object) -> str:
    if value in (None, "", "nan"):
        return "unknown"

    if isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
        return " > ".join(items) if items else "unknown"

    text = str(value).strip()
    if not text:
        return "unknown"

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text

    if isinstance(parsed, list):
        items = [str(item).strip() for item in parsed if str(item).strip()]
        return " > ".join(items) if items else "unknown"

    return text


def standardize_sample_dataset(df: pd.DataFrame) -> pd.DataFrame:
    expected_columns = {
        "sku",
        "name",
        "brand",
        "breadcrumbs",
        "final_price",
        "initial_price",
        "rating",
        "review_count",
    }
    missing = sorted(expected_columns - set(df.columns))
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Missing sample dataset columns: {missing_text}")

    result = pd.DataFrame(
        {
            "nm_id": df["sku"],
            "name": df["name"],
            "brand": df["brand"],
            "category": df["breadcrumbs"].map(_parse_breadcrumbs),
            "price": df["final_price"],
            "price_before_discount": df["initial_price"],
            "rating": df["rating"],
            "feedbacks": df["review_count"],
        }
    )

    if "url" in df.columns:
        result["product_url"] = df["url"]

    return result


def validate_columns(
    df: pd.DataFrame,
    required_columns: Iterable[str] = REQUIRED_COLUMNS,
) -> None:
    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Missing required columns: {missing_text}")


def clean_wb_data(df: pd.DataFrame) -> pd.DataFrame:
    validate_columns(df)

    result = df.copy()
    result = result.drop_duplicates(subset=["nm_id"]).reset_index(drop=True)

    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    for column in CATEGORICAL_COLUMNS:
        result[column] = (
            result[column]
            .fillna("unknown")
            .astype(str)
            .str.strip()
        )
        result.loc[result[column].eq(""), column] = "unknown"

    result = result.dropna(subset=["price", "price_before_discount", "rating"])

    result = result[result["price"] > 0]
    result = result[result["price_before_discount"] > 0]
    result = result[
        result["price_before_discount"] >= result["price"]
    ]
    result = result[result["rating"].between(0, 5)]
    result["feedbacks"] = result["feedbacks"].fillna(
        0
    )
    result = result[result["feedbacks"] >= 0]

    result = add_basic_features(result)
    return result.reset_index(drop=True)
