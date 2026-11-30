"""Detection engine: validate -> same preprocessing as training -> predict -> alerts -> history.

The saved models are complete sklearn Pipelines (impute -> signed log -> scale -> classifier), so
inference applies exactly the transformations fitted on the training split.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import settings
from src.alerts.alerts import build_alerts, severity_for
from src.data_processing.preprocess import normalize_label
from src.data_processing.validation import ValidationError
from src.model_training.trainer import BINARY_FILE, META_FILE, MULTI_FILE

logger = logging.getLogger(__name__)

MAX_INVALID_FRACTION = 0.5   # rows with more than half of the features invalid are rejected
UNCLASSIFIED = "Unclassified Attack"


class ModelNotFoundError(RuntimeError):
    """Raised when models have not been trained yet."""


@dataclass
class DetectionResult:
    results: pd.DataFrame
    alerts: list[dict[str, Any]]
    summary: dict[str, Any]
    analysis_id: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class DetectionEngine:
    def __init__(self, binary_model, multiclass_model, metadata: dict[str, Any]):
        self.binary = binary_model
        self.multiclass = multiclass_model
        self.metadata = metadata
        self.features: list[str] = list(metadata["feature_columns"])
        self.binary_name: str = metadata["binary"]["best_model"]
        self.multiclass_name: str | None = (metadata.get("multiclass") or {}).get("best_model")

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, models_dir: str | Path = settings.MODELS_DIR) -> "DetectionEngine":
        d = Path(models_dir)
        meta_path, bin_path, multi_path = d / META_FILE, d / BINARY_FILE, d / MULTI_FILE
        if not (meta_path.exists() and bin_path.exists()):
            raise ModelNotFoundError(
                f"No trained model in {d}. Run:  python -m src.model_training.trainer --data-dir data/raw")
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            binary = joblib.load(bin_path)
            multi = joblib.load(multi_path) if multi_path.exists() and metadata.get("multiclass") else None
        except Exception as exc:  # corrupted file / sklearn version mismatch
            logger.exception("Could not load models")
            raise ModelNotFoundError(f"Model files could not be loaded ({exc}). Retrain the models.") from exc
        logger.info("Loaded binary=%s multiclass=%s", metadata["binary"]["best_model"],
                    (metadata.get("multiclass") or {}).get("best_model"))
        return cls(binary, multi, metadata)

    # --------------------------------------------------------------- validation
    def validate(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
        """Return (X, kept_original_rows, n_invalid_rows).

        * Column names are matched case/whitespace-insensitively.
        * Every training feature must be present (clear error otherwise); extra columns are ignored.
        * Non-numeric / infinite cells become NaN; rows with > 50 % invalid cells are rejected, the
          rest are median-imputed by the pipeline (median learned on training data only).
        """
        if df is None or df.empty:
            raise ValidationError("No rows to analyse.")
        lookup: dict[str, str] = {}
        for col in df.columns:
            lookup.setdefault(str(col).strip().lower(), col)
        missing = [f for f in self.features if f.lower() not in lookup]
        if missing:
            preview = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
            raise ValidationError(
                f"{len(missing)} required feature column(s) missing: {preview}. "
                "The CSV must use the CIC-IDS2017 feature names used for training.")
        X = pd.DataFrame({f: pd.to_numeric(df[lookup[f.lower()]], errors="coerce") for f in self.features})
        X = X.replace([np.inf, -np.inf], np.nan)
        bad_fraction = X.isna().mean(axis=1)
        keep = (bad_fraction <= MAX_INVALID_FRACTION).to_numpy()
        n_invalid = int((~keep).sum())
        if not keep.any():
            raise ValidationError("Every row has more than 50% invalid feature values.")
        return X[keep], df.loc[keep], n_invalid

    # ---------------------------------------------------------------- inference
    def predict(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int, float]:
        """Return (per-flow results, invalid_rows, predict_seconds)."""
        X, kept, n_invalid = self.validate(df)
        t0 = time.perf_counter()
        is_attack = np.asarray(self.binary.predict(X)).astype(int) == 1
        conf = np.full(len(X), np.nan)
        if hasattr(self.binary, "predict_proba"):
            p_attack = self.binary.predict_proba(X)[:, 1]
            conf = np.where(is_attack, p_attack, 1.0 - p_attack)

        family = np.where(is_attack, UNCLASSIFIED, settings.BENIGN_LABEL).astype(object)
        family_conf = np.full(len(X), np.nan)
        if self.multiclass is not None and is_attack.any():
            Xa = X[is_attack]
            classes = list(self.multiclass.classes_)
            if hasattr(self.multiclass, "predict_proba"):
                proba = self.multiclass.predict_proba(Xa)
                if settings.BENIGN_LABEL in classes:  # a flagged flow must map to an ATTACK family
                    proba[:, classes.index(settings.BENIGN_LABEL)] = 0.0
                totals = proba.sum(axis=1)
                pick = proba.argmax(axis=1)
                fam = np.array(classes, dtype=object)[pick]
                fam = np.where(totals > 0, fam, UNCLASSIFIED)
                fam_conf = np.where(totals > 0, proba.max(axis=1) / np.where(totals > 0, totals, 1), np.nan)
            else:
                fam = np.asarray(self.multiclass.predict(Xa), dtype=object)
                fam = np.where(fam == settings.BENIGN_LABEL, UNCLASSIFIED, fam)
                fam_conf = np.full(len(Xa), np.nan)
            family[is_attack] = fam
            family_conf[is_attack] = fam_conf
        elapsed = time.perf_counter() - t0

        conf_list = [None if c != c else float(c) for c in conf]
        severity = ["INFO" if not a else severity_for(f, c)
                    for a, f, c in zip(is_attack, family, conf_list)]
        src_col = self._find(kept, settings.IP_COLUMN_CANDIDATES["src_ip"])
        dst_col = self._find(kept, settings.IP_COLUMN_CANDIDATES["dst_ip"])
        res = pd.DataFrame({
            "row_index": kept.index.to_numpy() if kept.index.is_unique else np.arange(len(kept)),
            "src_ip": kept[src_col].astype(str).to_numpy() if src_col else None,
            "dst_ip": kept[dst_col].astype(str).to_numpy() if dst_col else None,
            "predicted_class": np.where(is_attack, "Attack", "Normal"),
            "attack_type": family,
            "confidence": conf,
            "family_confidence": family_conf,
            "severity": severity,
            "status": np.where(is_attack, "FLAGGED", "CLEAR"),
        })
        label_col = self._find(kept, (settings.LABEL_COLUMN.lower(),))
        if label_col:
            res["true_label"] = kept[label_col].map(normalize_label).to_numpy()
        return res.reset_index(drop=True), n_invalid, elapsed

    @staticmethod
    def _find(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
        lower = {str(c).strip().lower(): c for c in df.columns}
        for cand in candidates:
            if cand in lower:
                return lower[cand]
        return None

    # ------------------------------------------------------------------ analyse
    def analyze(self, df: pd.DataFrame, source: str = "upload", db=None) -> DetectionResult:
        """Predict, build alerts, and (if `db` is given) persist analysis, detections and alerts."""
        results, n_invalid, elapsed = self.predict(df)
        alerts = build_alerts(results, self.binary_name)
        total = int(len(results))
        malicious = int((results["predicted_class"] == "Attack").sum())
        conf = results["confidence"].dropna()
        summary: dict[str, Any] = {
            "source": source, "total": total, "normal": total - malicious, "malicious": malicious,
            "invalid_rows": n_invalid, "predict_seconds": elapsed,
            "avg_confidence": float(conf.mean()) if len(conf) else None,
            "attack_distribution": results.loc[results["predicted_class"] == "Attack", "attack_type"]
                                          .value_counts().to_dict(),
            "binary_model": self.binary_name, "multiclass_model": self.multiclass_name,
        }
        if "true_label" in results.columns:
            truth_attack = results["true_label"] != settings.BENIGN_LABEL
            pred_attack = results["predicted_class"] == "Attack"
            summary["ground_truth"] = {
                "rows": total,
                "binary_accuracy": float((truth_attack == pred_attack).mean()),
                "missed_attacks": int((truth_attack & ~pred_attack).sum()),
                "false_alarms": int((~truth_attack & pred_attack).sum()),
            }
        analysis_id = None
        if db is not None:
            analysis_id = db.create_analysis(source, total, total - malicious, malicious, n_invalid,
                                             self.binary_name, self.multiclass_name)
            db.insert_detections(analysis_id, results)
            if alerts:
                db.insert_alerts(analysis_id, alerts)
        summary["analysis_id"] = analysis_id
        logger.info("Analysis %s: %d flows, %d malicious, %d invalid", analysis_id, total, malicious, n_invalid)
        return DetectionResult(results, alerts, summary, analysis_id)
