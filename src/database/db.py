"""SQLite persistence layer. All queries are parameterised (no string-built SQL from user input)."""
from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from src.reporting.csv_safety import to_csv_bytes

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,
    total_records INTEGER NOT NULL,
    normal_count INTEGER NOT NULL,
    malicious_count INTEGER NOT NULL,
    invalid_rows INTEGER NOT NULL DEFAULT 0,
    binary_model TEXT,
    multiclass_model TEXT
);
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    row_index INTEGER,
    src_ip TEXT,
    dst_ip TEXT,
    predicted_class TEXT NOT NULL,
    attack_type TEXT NOT NULL,
    confidence REAL,
    severity TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    attack_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    flow_count INTEGER NOT NULL,
    avg_confidence REAL,
    explanation TEXT,
    recommendation TEXT,
    status TEXT NOT NULL DEFAULT 'OPEN'
);
CREATE TABLE IF NOT EXISTS model_info (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    task TEXT NOT NULL,
    model_name TEXT NOT NULL,
    dataset TEXT,
    accuracy REAL, f1 REAL, fpr REAL, roc_auc REAL, train_time_s REAL,
    artifact_path TEXT
);
CREATE INDEX IF NOT EXISTS idx_det_analysis ON detections(analysis_id);
CREATE INDEX IF NOT EXISTS idx_det_type ON detections(attack_type);
CREATE INDEX IF NOT EXISTS idx_alert_analysis ON alerts(analysis_id);
"""

ALERT_STATUSES = {"OPEN", "ACKNOWLEDGED", "RESOLVED"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _none_if_nan(value: Any) -> Any:
    return None if value is None or (isinstance(value, float) and value != value) else value


class IDSDatabase:
    """Thin wrapper around a SQLite file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            logger.exception("Database error")
            raise
        finally:
            conn.close()

    def _df(self, sql: str, params: tuple | list = ()) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(sql, conn, params=params)

    # ---------------------------------------------------------------- writes
    def create_analysis(self, source: str, total: int, normal: int, malicious: int, invalid: int = 0,
                        binary_model: str | None = None, multiclass_model: str | None = None) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO analyses (created_at, source, total_records, normal_count, malicious_count,"
                " invalid_rows, binary_model, multiclass_model) VALUES (?,?,?,?,?,?,?,?)",
                (_now(), source, total, normal, malicious, invalid, binary_model, multiclass_model))
            return int(cur.lastrowid)

    def insert_detections(self, analysis_id: int, results: pd.DataFrame) -> int:
        ts = _now()
        rows = [(analysis_id, ts, int(r.row_index), _none_if_nan(r.src_ip), _none_if_nan(r.dst_ip),
                 r.predicted_class, r.attack_type, _none_if_nan(r.confidence), r.severity, r.status)
                for r in results.itertuples(index=False)]
        with self._conn() as conn:
            conn.executemany(
                "INSERT INTO detections (analysis_id, created_at, row_index, src_ip, dst_ip, predicted_class,"
                " attack_type, confidence, severity, status) VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def insert_alerts(self, analysis_id: int, alerts: list[dict[str, Any]]) -> int:
        rows = [(analysis_id, a["created_at"], a["attack_type"], a["severity"], a["flow_count"],
                 a.get("avg_confidence"), a.get("explanation"), a.get("recommendation")) for a in alerts]
        with self._conn() as conn:
            conn.executemany(
                "INSERT INTO alerts (analysis_id, created_at, attack_type, severity, flow_count,"
                " avg_confidence, explanation, recommendation) VALUES (?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def insert_model_info(self, task: str, model_name: str, dataset: str, metrics: dict[str, Any],
                          artifact_path: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO model_info (created_at, task, model_name, dataset, accuracy, f1, fpr, roc_auc,"
                " train_time_s, artifact_path) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (_now(), task, model_name, dataset, metrics.get("accuracy"), metrics.get("f1"),
                 metrics.get("fpr"), metrics.get("roc_auc"), metrics.get("train_time_s"), artifact_path))

    def update_alert_status(self, alert_id: int, status: str) -> None:
        if status not in ALERT_STATUSES:
            raise ValueError(f"Invalid status {status!r}; expected one of {sorted(ALERT_STATUSES)}")
        with self._conn() as conn:
            conn.execute("UPDATE alerts SET status = ? WHERE id = ?", (status, int(alert_id)))

    # ----------------------------------------------------------------- reads
    def get_analyses(self, limit: int = 100) -> pd.DataFrame:
        return self._df("SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (int(limit),))

    def get_analysis(self, analysis_id: int) -> dict[str, Any] | None:
        df = self._df("SELECT * FROM analyses WHERE id = ?", (int(analysis_id),))
        return None if df.empty else df.iloc[0].to_dict()

    def get_alerts(self, severity: str | None = None, status: str | None = None,
                   analysis_id: int | None = None, limit: int = 1000) -> pd.DataFrame:
        sql, params = "SELECT * FROM alerts WHERE 1=1", []
        if severity:
            sql += " AND severity = ?"; params.append(severity)
        if status:
            sql += " AND status = ?"; params.append(status)
        if analysis_id:
            sql += " AND analysis_id = ?"; params.append(int(analysis_id))
        sql += " ORDER BY id DESC LIMIT ?"; params.append(min(int(limit), 100_000))
        return self._df(sql, params)

    def get_detections(self, analysis_id: int | None = None, attack_type: str | None = None,
                       severity: str | None = None, predicted_class: str | None = None,
                       start_date: str | None = None, end_date: str | None = None,
                       search: str | None = None, limit: int = 1000, offset: int = 0) -> pd.DataFrame:
        """Filter detections. Dates are 'YYYY-MM-DD' (UTC). `search` matches IPs and attack type."""
        sql, params = "SELECT * FROM detections WHERE 1=1", []
        for col, val in (("analysis_id", analysis_id), ("attack_type", attack_type),
                         ("severity", severity), ("predicted_class", predicted_class)):
            if val not in (None, ""):
                sql += f" AND {col} = ?"  # col comes from the fixed tuple above, never from user input
                params.append(val)
        if start_date:
            sql += " AND substr(created_at, 1, 10) >= ?"; params.append(start_date)
        if end_date:
            sql += " AND substr(created_at, 1, 10) <= ?"; params.append(end_date)
        if search:
            esc = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like = f"%{esc}%"
            sql += (" AND (src_ip LIKE ? ESCAPE '\\' OR dst_ip LIKE ? ESCAPE '\\'"
                    " OR attack_type LIKE ? ESCAPE '\\')")
            params += [like, like, like]
        sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
        params += [min(int(limit), 100_000), max(int(offset), 0)]
        return self._df(sql, params)

    def get_overview_stats(self) -> dict[str, int]:
        df = self._df("SELECT COUNT(*) AS analyses, COALESCE(SUM(total_records),0) AS total,"
                      " COALESCE(SUM(normal_count),0) AS normal, COALESCE(SUM(malicious_count),0) AS malicious"
                      " FROM analyses")
        stats = {k: int(v) for k, v in df.iloc[0].items()}
        open_alerts = self._df("SELECT COUNT(*) AS n FROM alerts WHERE status = 'OPEN'")
        stats["open_alerts"] = int(open_alerts.iloc[0]["n"])
        return stats

    def get_attack_distribution(self, analysis_id: int | None = None) -> pd.DataFrame:
        sql = "SELECT attack_type, COUNT(*) AS count FROM detections"
        params: list[Any] = []
        if analysis_id:
            sql += " WHERE analysis_id = ?"; params.append(int(analysis_id))
        sql += " GROUP BY attack_type ORDER BY count DESC"
        return self._df(sql, params)

    def get_timeline(self) -> pd.DataFrame:
        return self._df("SELECT id, created_at, source, normal_count, malicious_count FROM analyses ORDER BY id")

    def get_model_info(self) -> pd.DataFrame:
        return self._df("SELECT * FROM model_info ORDER BY id DESC")

    def export_detections_csv(self, path: str | Path, **filters: Any) -> Path:
        """Write filtered detections to `path` (formula-injection safe) and return the path."""
        df = self.get_detections(**filters)
        out = Path(path)
        out.write_bytes(to_csv_bytes(df))
        return out
