from __future__ import annotations

import numpy as np
import pandas as pd


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    result["discount_amount"] = (
        result["price_before_discount"] - result["price"]
    ).clip(lower=0)

    denominator = result["price_before_discount"].replace(0, np.nan)
    result["discount_percent"] = (
        100 * result["discount_amount"] / denominator
    ).fillna(0.0)

    result["log_price"] = np.log1p(result["price"].clip(lower=0))
    result["has_brand"] = (
        result["brand"].fillna("").str.strip().ne("").astype(int)
    )
    result["name_length"] = result["name"].fillna("").str.len()

    return result
