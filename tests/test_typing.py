import pandas as pd

from app.datasets.typing import type_dataset


def test_sample_types(data):
    types = {c.name: c.type for c in data.columns}
    assert types["id"] == "id"
    assert types["age"] == "numeric"
    assert types["gender"] == "binary"
    assert types["city"] == "categorical"
    assert types["job_satisfaction"] == "ordinal"
    assert types["promoted"] == "binary"


def test_persian_digits_and_thousands_are_numbers():
    frame = pd.DataFrame({"x": ["۱۲", "1,200", "3.5", None, "۴۵"] * 4})
    ds = type_dataset(frame, dataset_id="t", version=1, name="t", is_sample=False, overrides={})
    assert ds.columns[0].type == "numeric"
    assert ds.numeric["x"][:3].tolist() == [12.0, 1200.0, 3.5]


def test_date_column_with_blank_cells():
    frame = pd.DataFrame({"d": pd.to_datetime(["2024-01-01", None, "2024-03-05"] * 5)})   # blanks are NaT after cleaning
    ds = type_dataset(frame, dataset_id="t", version=1, name="t", is_sample=False, overrides={})
    assert ds.columns[0].type == "date" and ds.columns[0].n_missing == 5


def test_type_override_and_positive_level(frame):
    ds = type_dataset(frame, dataset_id="t", version=2, name="t", is_sample=False,
                      overrides={"types": {"age": "ignore"}, "positive": {"gender": "Male"}})
    assert not ds.column("age").usable
    assert ds.column("gender").levels[1] == "Male"
