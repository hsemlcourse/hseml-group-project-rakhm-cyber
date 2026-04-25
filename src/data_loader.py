from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_dataset(path: str | Path) -> pd.DataFrame:
    dataset_path = Path(path)
    suffix = dataset_path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(dataset_path)
    if suffix == ".parquet":
        return pd.read_parquet(dataset_path)
    if suffix == ".json":
        return pd.read_json(dataset_path)

    raise ValueError(f"Unsupported dataset format: {suffix}")


def save_dataset(df: pd.DataFrame, path: str | Path) -> None:
    dataset_path = Path(path)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = dataset_path.suffix.lower()

    if suffix == ".csv":
        df.to_csv(dataset_path, index=False)
        return
    if suffix == ".parquet":
        df.to_parquet(dataset_path, index=False)
        return
    if suffix == ".json":
        df.to_json(dataset_path, orient="records", force_ascii=False)
        return

    raise ValueError(f"Unsupported dataset format: {suffix}")
