"""Memory-friendly loading of CIC-IDS2017-style CSV folders."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config import settings
from src.data_processing.preprocess import clean_dataframe

logger = logging.getLogger(__name__)


def load_csv_directory(
    directory: str | Path,
    chunksize: int = 10_000,
    sample_frac: float | None = None,
    seed: int = settings.RANDOM_STATE,
) -> pd.DataFrame:
    """Read every *.csv in `directory` in chunks, clean each chunk, downcast to float32.

    Chunked reading + float32 keeps peak RAM far below the size of the raw CSVs, which matters
    on a 16 GB laptop (CIC-IDS2017 has ~2.8 M rows x 79 columns).
    """
    files = sorted(Path(directory).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No .csv files found in {directory}")
    parts: list[pd.DataFrame] = []
    for path in files:
        logger.info("Loading %s", path.name)
        for chunk in pd.read_csv(path, chunksize=chunksize, encoding="latin-1",
                                 skipinitialspace=True, low_memory=False):
            if sample_frac and sample_frac < 1:
                chunk = chunk.sample(frac=sample_frac, random_state=seed)
            cleaned, _ = clean_dataframe(chunk, drop_duplicates=False)
            num_cols = [c for c in cleaned.columns if c != settings.LABEL_COLUMN]
            cleaned[num_cols] = cleaned[num_cols].astype("float32")
            parts.append(cleaned)
    df = pd.concat(parts, ignore_index=True)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    logger.info("Loaded %d rows from %d files (%d duplicates removed)", len(df), len(files), before - len(df))
    return df
