import pandas as pd

from src.data_loader import load_dataset, save_dataset
from src.preprocessing import clean_wb_data, standardize_sample_dataset


def test_clean_wb_data_removes_invalid_rows_and_adds_features() -> None:
    raw = pd.DataFrame(
        {
            "nm_id": [1, 1, 2, 3],
            "name": ["Товар A", "Товар A дубль", "Товар B", None],
            "brand": ["BrandA", "BrandA", "", "BrandC"],
            "category": ["Одежда", "Одежда", "Обувь", None],
            "price": [1000, 1000, 0, 1500],
            "price_before_discount": [1500, 1500, 1000, 2000],
            "rating": [4.8, 4.8, 4.2, 5.1],
            "feedbacks": [10, 10, 5, 7],
        }
    )

    cleaned = clean_wb_data(raw)

    assert len(cleaned) == 1
    assert cleaned.loc[0, "nm_id"] == 1
    assert cleaned.loc[0, "discount_amount"] == 500
    assert round(cleaned.loc[0, "discount_percent"], 2) == 33.33
    assert cleaned.loc[0, "has_brand"] == 1
    assert cleaned.loc[0, "name_length"] > 0


def test_save_and_load_dataset_roundtrip(tmp_path) -> None:
    df = pd.DataFrame({"nm_id": [1, 2], "price": [100.0, 200.0]})
    path = tmp_path / "sample.csv"

    save_dataset(df, path)
    loaded = load_dataset(path)

    assert loaded.to_dict(orient="list") == {
        "nm_id": [1, 2],
        "price": [100.0, 200.0],
    }


def test_standardize_sample_dataset_maps_columns() -> None:
    raw = pd.DataFrame(
        {
            "sku": [123],
            "name": ["Шапка"],
            "brand": ["ANAM"],
            "breadcrumbs": ['["Аксессуары","Головные уборы","ANAM"]'],
            "final_price": [395],
            "initial_price": [2000],
            "rating": [4.9],
            "review_count": [305],
            "url": ["https://www.wildberries.ru/catalog/123/detail.aspx"],
        }
    )

    standardized = standardize_sample_dataset(raw)

    assert standardized.loc[0, "nm_id"] == 123
    assert standardized.loc[0, "category"] == (
        "Аксессуары > Головные уборы > ANAM"
    )
    assert standardized.loc[0, "price"] == 395
    assert standardized.loc[0, "price_before_discount"] == 2000
    assert standardized.loc[0, "feedbacks"] == 305
