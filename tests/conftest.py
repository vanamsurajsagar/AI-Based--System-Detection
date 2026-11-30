"""Shared fixtures. A small model is trained ONCE per test session on SYNTHETIC data (a few seconds)."""
from __future__ import annotations

import pytest

from src.data_processing.synthetic import generate_synthetic_flows
from src.database.db import IDSDatabase
from src.detection.engine import DetectionEngine
from src.model_training.trainer import train_all


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    df = generate_synthetic_flows(n=4000, seed=42)
    train_all(df, "SYNTHETIC test data", True, models_dir=d, write_demo=False)
    return d


@pytest.fixture(scope="session")
def engine(models_dir):
    return DetectionEngine.load(models_dir)


@pytest.fixture()
def unseen_flows():
    """Fresh synthetic flows from another seed (never seen in training)."""
    return generate_synthetic_flows(n=1500, seed=99)


@pytest.fixture()
def db(tmp_path):
    return IDSDatabase(tmp_path / "test.db")
