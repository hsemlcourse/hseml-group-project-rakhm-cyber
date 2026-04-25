from __future__ import annotations

import argparse
from pathlib import Path

from src.data_loader import load_dataset, save_dataset
from src.preprocessing import clean_wb_data, standardize_sample_dataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standardize and clean the Wildberries sample dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/wildberries_sample_1001.csv"),
        help="Path to raw sample dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/wb_products_processed.csv"),
        help="Path to cleaned dataset.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    raw_df = load_dataset(args.input)
    standardized_df = standardize_sample_dataset(raw_df)
    cleaned_df = clean_wb_data(standardized_df)
    save_dataset(cleaned_df, args.output)
    print(f"Saved {len(cleaned_df)} rows to {args.output}")


if __name__ == "__main__":
    main()
