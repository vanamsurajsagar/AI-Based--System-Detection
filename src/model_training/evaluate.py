"""Evaluation metrics (all computed from real predictions)."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def _scores(model, X: pd.DataFrame) -> np.ndarray | None:
    """Probability (or decision value) of the positive class; None if unavailable."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def evaluate_binary(model, X_test: pd.DataFrame, y_test: np.ndarray) -> dict[str, Any]:
    """Metrics for Normal(0) vs Attack(1). Positive class = Attack."""
    t0 = time.perf_counter()
    pred = model.predict(X_test)
    predict_time = time.perf_counter() - t0
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    roc = None
    scores = _scores(model, X_test)
    if scores is not None and len(np.unique(y_test)) == 2:
        roc = float(roc_auc_score(y_test, scores))
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "roc_auc": roc,
        "predict_time_s": float(predict_time),
        "test_rows": int(len(y_test)),
        "confusion_matrix": cm.tolist(),
        "labels": ["Normal", "Attack"],
    }


def evaluate_multiclass(model, X_test: pd.DataFrame, y_test: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    """Metrics for attack-family classification (macro averages treat every family equally)."""
    t0 = time.perf_counter()
    pred = model.predict(X_test)
    predict_time = time.perf_counter() - t0
    cm = confusion_matrix(y_test, pred, labels=class_names)
    roc = None
    if hasattr(model, "predict_proba") and len(np.unique(y_test)) == len(class_names) > 2:
        try:
            roc = float(roc_auc_score(y_test, model.predict_proba(X_test), multi_class="ovr",
                                      average="macro", labels=class_names))
        except ValueError:
            roc = None
    report = classification_report(y_test, pred, labels=class_names, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
        "roc_auc": roc,
        "predict_time_s": float(predict_time),
        "test_rows": int(len(y_test)),
        "confusion_matrix": cm.tolist(),
        "labels": list(class_names),
        "per_class": {k: {m: float(v) for m, v in d.items()} for k, d in report.items() if isinstance(d, dict)},
    }
