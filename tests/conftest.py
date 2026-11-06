"""Shared fixtures. Analysis tests need no database or Redis (the cache degrades to recomputation)."""

import pandas as pd
import pytest

from app.core.i18n import current_language
from app.datasets.sample import sample_frame
from app.datasets.typing import TypedDataset, type_dataset


@pytest.fixture(autouse=True)
def english():
    token = current_language.set("en")
    yield
    current_language.reset(token)


@pytest.fixture(scope="session")
def frame() -> pd.DataFrame:
    return sample_frame("en")


@pytest.fixture()
def data(frame) -> TypedDataset:
    return type_dataset(frame, dataset_id="test", version=1, name="sample", is_sample=True, overrides={})
