"""Safe parsing of user-uploaded CSV files."""
from __future__ import annotations

import io
import logging
import re
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError, ParserError

from config import settings

logger = logging.getLogger(__name__)


class ValidationError(ValueError):
    """Raised for any user-facing input problem."""


def safe_filename(name: str) -> str:
    """Basename only, restricted charset (used for DB 'source' field)."""
    base = Path(str(name)).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base)[:100] or "upload.csv"


def parse_csv_bytes(
    data: bytes,
    filename: str,
    max_mb: float = settings.MAX_UPLOAD_MB,
    max_rows: int = settings.MAX_UPLOAD_ROWS,
) -> pd.DataFrame:
    """Validate and parse uploaded CSV bytes. Raises ValidationError with a readable message."""
    if not str(filename).lower().endswith(".csv"):
        raise ValidationError("Only .csv files are accepted.")
    if not data:
        raise ValidationError("The file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise ValidationError(f"File is larger than the {max_mb:g} MB limit.")
    if b"\x00" in data[:4096]:
        raise ValidationError("File looks binary, not a text CSV.")

    df = None
    for encoding in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=encoding, skipinitialspace=True,
                             nrows=max_rows + 1, low_memory=False)
            break
        except UnicodeDecodeError:
            continue
        except EmptyDataError as exc:
            raise ValidationError("The file contains no data.") from exc
        except ParserError as exc:
            raise ValidationError(f"The CSV is malformed: {exc}") from exc
    if df is None:
        raise ValidationError("Could not decode the file as UTF-8 or Latin-1 text.")
    if len(df) > max_rows:
        raise ValidationError(f"File has more than {max_rows:,} rows; split it into smaller files.")
    if df.empty or df.shape[1] < 2:
        raise ValidationError("The CSV needs a header row, at least one data row and 2+ columns.")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    return df
