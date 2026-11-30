"""Train, compare, select and save the binary (Normal/Attack) and multiclass (attack family) models.

Run from the project root:
    python -m src.model_training.trainer --data-dir data/raw          # real CIC-IDS2017 CSVs
    python -m src.model_training.trainer --synthetic 40000            # synthetic smoke test ONLY

Outputs (all produced from real model runs, nothing hardcoded):
    models/binary_model.joblib, models/multiclass_model.joblib, models/metadata.json
    data/processed/demo_flows.csv (sample for the dashboard demo)
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split

from config import settings
from config.logging_setup import setup_logging
from src.data_processing.loader import load_csv_directory
from src.data_processing.preprocess import (cap_per_class, clean_dataframe, get_feature_columns,
                                            make_binary_target, split_train_test)
from src.data_processing.synthetic import generate_synthetic_flows
from src.model_training.evaluate import evaluate_binary, evaluate_multiclass
from src.model_training.pipeline import SLOW_MODELS, build_models, tuning_space

logger = logging.getLogger(__name__)

BINARY_FILE = "binary_model.joblib"
MULTI_FILE = "multiclass_model.joblib"
META_FILE = "metadata.json"


def _stratified_sample(df: pd.DataFrame, col: str, n: int, seed: int) -> pd.DataFrame:
    """At most `n` rows, keeping class proportions when possible."""
    if len(df) <= n:
        return df
    try:
        return train_test_split(df, train_size=n, stratify=df[col], random_state=seed)[0]
    except ValueError:  # a class has a single member
        return df.sample(n=n, random_state=seed)


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy types so json.dump never fails."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    return obj


def _has_proba(model) -> bool:
    return hasattr(model, "predict_proba")


def _run_models(
    task: str,
    models: dict[str, Any],
    X_train: pd.DataFrame, y_train: np.ndarray,
    X_test: pd.DataFrame, y_test: np.ndarray,
    evaluator: Callable[[Any, pd.DataFrame, np.ndarray], dict[str, Any]],
    cv_folds: int, cv_scoring: str, seed: int,
    sub_train: tuple[pd.DataFrame, np.ndarray] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Fit every model, time it, evaluate on the held-out test set. Returns (fitted, results)."""
    fitted: dict[str, Any] = {}
    results: dict[str, dict[str, Any]] = {}
    for name, model in models.items():
        Xt, yt = (sub_train if (name in SLOW_MODELS and sub_train is not None) else (X_train, y_train))
        logger.info("[%s] training %s on %d rows", task, name, len(Xt))
        t0 = time.perf_counter()
        model.fit(Xt, yt)
        train_time = time.perf_counter() - t0
        metrics = evaluator(model, X_test, y_test)
        metrics["train_time_s"] = float(train_time)
        metrics["train_rows_used"] = int(len(Xt))
        metrics["has_probability"] = _has_proba(model)
        if cv_folds and cv_folds >= 2:
            cv_X, cv_y = Xt, yt
            if len(cv_X) > settings.TUNING_MAX_ROWS:
                idx = np.random.default_rng(seed).choice(len(cv_X), settings.TUNING_MAX_ROWS, replace=False)
                cv_X, cv_y = cv_X.iloc[idx], np.asarray(cv_y)[idx]
            try:
                skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
                scores = cross_val_score(clone(model), cv_X, cv_y, cv=skf, scoring=cv_scoring, n_jobs=1)
                metrics["cv_score_mean"] = float(scores.mean())
                metrics["cv_score_std"] = float(scores.std())
                metrics["cv_scoring"] = cv_scoring
            except ValueError as exc:  # e.g. a class with fewer members than folds
                logger.warning("CV skipped for %s/%s: %s", task, name, exc)
        logger.info("[%s] %s  acc=%.4f f1=%.4f  train=%.1fs", task, name, metrics["accuracy"],
                    metrics["f1"], train_time)
        fitted[name] = model
        results[name] = metrics
    return fitted, results


def select_best(results: dict[str, dict[str, Any]], fitted: dict[str, Any], binary: bool) -> str:
    """Best F1 among models that expose probabilities (needed for confidence scores).

    Binary ties are broken by the lower false-positive rate. Selection uses F1, not accuracy.
    """
    candidates = [n for n in results if _has_proba(fitted[n])] or list(results)
    if binary:
        return max(candidates, key=lambda n: (round(results[n]["f1"], 6), -results[n]["fpr"]))
    return max(candidates, key=lambda n: results[n]["f1"])


def train_all(
    df: pd.DataFrame,
    dataset_name: str,
    is_synthetic: bool,
    models_dir: Path = settings.MODELS_DIR,
    max_per_class: int = settings.DEFAULT_MAX_PER_CLASS,
    max_test_rows: int = settings.DEFAULT_MAX_TEST_ROWS,
    tune: bool = False,
    cv_folds: int = 0,
    seed: int = settings.RANDOM_STATE,
    write_demo: bool = True,
    db=None,
) -> dict[str, Any]:
    """Full training run. Returns the metadata dict that is also written to models/metadata.json."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    cleaned, clean_report = clean_dataframe(df, drop_duplicates=True)
    label = settings.LABEL_COLUMN
    features = get_feature_columns(cleaned)
    if not features:
        raise ValueError("No numeric feature columns found after cleaning.")
    class_dist = cleaned[label].value_counts().to_dict()
    if settings.BENIGN_LABEL not in class_dist or len(class_dist) < 2:
        raise ValueError(f"Dataset needs {settings.BENIGN_LABEL} flows and at least one attack class; "
                         f"found {class_dist}")
    logger.info("Cleaned dataset: %d rows, %d features, classes=%s", len(cleaned), len(features), class_dist)

    # ---- split BEFORE any resampling or fitting (no leakage); scaling lives inside the pipelines
    train_df, test_df = split_train_test(cleaned, seed=seed)
    if len(test_df) > max_test_rows:
        test_df = test_df.sample(n=max_test_rows, random_state=seed).reset_index(drop=True)
    train_df = cap_per_class(train_df, label, max_per_class, seed)
    X_train, X_test = train_df[features], test_df[features]

    # ---- BINARY
    y_train_b = make_binary_target(train_df[label]).to_numpy()
    y_test_b = make_binary_target(test_df[label]).to_numpy()
    if len(np.unique(y_train_b)) < 2 or len(np.unique(y_test_b)) < 2:
        raise ValueError("Train/test split lacks one of the two classes; provide more data.")
    sub_b = _stratified_sample(train_df.assign(_y=y_train_b), "_y", settings.SVM_KNN_MAX_TRAIN_ROWS, seed)
    sub_train_b = (sub_b[features], sub_b["_y"].to_numpy())

    models_b = build_models()
    tuning_info: dict[str, Any] | None = None
    if tune:
        tuning_info = _tune_random_forest(models_b, X_train, y_train_b, seed)
    fitted_b, res_b = _run_models("binary", models_b, X_train, y_train_b, X_test, y_test_b,
                                  evaluate_binary, cv_folds, "f1", seed, sub_train_b)
    best_b = select_best(res_b, fitted_b, binary=True)

    # ---- MULTICLASS (families with enough samples)
    train_counts = train_df[label].value_counts()
    kept = sorted(c for c, n in train_counts.items() if n >= settings.MIN_CLASS_SAMPLES)
    dropped = sorted(set(train_counts.index) - set(kept))
    multi_meta: dict[str, Any] | None = None
    fitted_m: dict[str, Any] = {}
    best_m = None
    if len(kept) >= 2:
        tr_m = train_df[train_df[label].isin(kept)].reset_index(drop=True)
        te_m = test_df[test_df[label].isin(kept)].reset_index(drop=True)
        sub_m = _stratified_sample(tr_m, label, settings.SVM_KNN_MAX_TRAIN_ROWS, seed)
        fitted_m, res_m = _run_models(
            "multiclass", build_models(), tr_m[features], tr_m[label].to_numpy(),
            te_m[features], te_m[label].to_numpy(),
            lambda m, X, y: evaluate_multiclass(m, X, y, kept),
            cv_folds, "f1_macro", seed, (sub_m[features], sub_m[label].to_numpy()))
        best_m = select_best(res_m, fitted_m, binary=False)
        multi_meta = {"classes": kept, "dropped_classes": dropped, "best_model": best_m, "results": res_m,
                      "artifact": MULTI_FILE, "test_rows": int(len(te_m)),
                      "selection_rule": "highest macro-F1 among models with probability output"}
        joblib.dump(fitted_m[best_m], models_dir / MULTI_FILE)
    else:
        logger.warning("Fewer than 2 classes with >= %d samples; multiclass model skipped.",
                       settings.MIN_CLASS_SAMPLES)
        (models_dir / MULTI_FILE).unlink(missing_ok=True)

    joblib.dump(fitted_b[best_b], models_dir / BINARY_FILE)

    # ---- feature importance (Random Forest, binary task) - real values from the fitted forest
    importance: list[dict[str, Any]] = []
    rf = fitted_b.get("Random Forest")
    if rf is not None:
        imp = rf.named_steps["clf"].feature_importances_
        order = np.argsort(imp)[::-1][:20]
        importance = [{"feature": features[i], "importance": float(imp[i])} for i in order]

    metadata = _json_safe({
        "project": settings.PROJECT_NAME,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "dataset": {"name": dataset_name, "is_synthetic": bool(is_synthetic),
                    "rows_raw": int(len(df)), "rows_clean": int(len(cleaned)), "cleaning": clean_report,
                    "class_distribution": class_dist},
        "feature_columns": features,
        "split": {"train_rows_after_cap": int(len(train_df)), "test_rows": int(len(test_df)),
                  "test_size": settings.TEST_SIZE, "max_per_class": max_per_class, "seed": seed},
        "binary": {"best_model": best_b, "results": res_b, "artifact": BINARY_FILE,
                   "selection_rule": "highest F1 (ties: lower FPR) among models with probability output"},
        "multiclass": multi_meta,
        "feature_importance": importance,
        "tuning": tuning_info,
        "cv_folds": cv_folds,
    })
    (models_dir / META_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved models and metadata to %s (binary=%s, multiclass=%s)", models_dir, best_b, best_m)

    if write_demo:
        settings.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        demo = test_df.sample(n=min(2000, len(test_df)), random_state=seed)
        demo.to_csv(settings.DATA_PROCESSED / "demo_flows.csv", index=False)

    if db is not None:
        for task, best, res, art in (("binary", best_b, res_b, BINARY_FILE), ("multiclass", best_m, None, MULTI_FILE)):
            if task == "multiclass" and multi_meta:
                res = multi_meta["results"]
            if best and res:
                db.insert_model_info(task, best, dataset_name, res[best], str(models_dir / art))
    return metadata


def _tune_random_forest(models: dict[str, Any], X: pd.DataFrame, y: np.ndarray, seed: int) -> dict[str, Any]:
    """Randomised search over the RF space (3-fold CV, F1). Replaces the RF pipeline in `models`."""
    if len(X) > settings.TUNING_MAX_ROWS:
        idx = np.random.default_rng(seed).choice(len(X), settings.TUNING_MAX_ROWS, replace=False)
        X, y = X.iloc[idx], y[idx]
    search = RandomizedSearchCV(models["Random Forest"], tuning_space(), n_iter=8, cv=3, scoring="f1",
                                random_state=seed, n_jobs=1)
    search.fit(X, y)
    models["Random Forest"] = clone(models["Random Forest"]).set_params(**search.best_params_)
    logger.info("RF tuning best params %s (cv f1=%.4f)", search.best_params_, search.best_score_)
    return {"model": "Random Forest", "best_params": search.best_params_, "cv_f1": float(search.best_score_),
            "rows_used": int(len(X))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the AI-IDS models.")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--data-dir", type=Path, default=settings.DATA_RAW,
                     help="Folder with CIC-IDS2017 *.csv files (default: data/raw)")
    src.add_argument("--synthetic", type=int, metavar="N", help="Use N SYNTHETIC flows (smoke test only)")
    parser.add_argument("--sample-frac", type=float, default=None,
                        help="Randomly keep this fraction of each CSV chunk (e.g. 0.3) to save RAM/time")
    parser.add_argument("--max-per-class", type=int, default=settings.DEFAULT_MAX_PER_CLASS)
    parser.add_argument("--max-test-rows", type=int, default=settings.DEFAULT_MAX_TEST_ROWS)
    parser.add_argument("--tune", action="store_true", help="Randomised hyper-parameter search for Random Forest")
    parser.add_argument("--cv", type=int, default=0, metavar="K", help="K-fold cross-validation per model (0=off)")
    parser.add_argument("--models-dir", type=Path, default=settings.MODELS_DIR)
    args = parser.parse_args()
    setup_logging()

    from src.database.db import IDSDatabase  # local import keeps module import light
    if args.synthetic:
        df = generate_synthetic_flows(n=args.synthetic, seed=settings.RANDOM_STATE)
        name, synthetic = f"SYNTHETIC ({args.synthetic} generated flows) - not real traffic", True
    else:
        df = load_csv_directory(args.data_dir, sample_frac=args.sample_frac)
        name, synthetic = "CIC-IDS2017 (MachineLearningCVE CSVs)", False
    meta = train_all(df, name, synthetic, models_dir=args.models_dir, max_per_class=args.max_per_class,
                     max_test_rows=args.max_test_rows, tune=args.tune, cv_folds=args.cv,
                     write_demo=not synthetic, db=IDSDatabase(settings.DB_PATH))
    if synthetic:  # unseen synthetic sample WITH IPs and injected bad values, to demo validation
        settings.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        generate_synthetic_flows(n=2000, seed=7).to_csv(settings.DATA_PROCESSED / "demo_flows.csv", index=False)

    print(f"\nDataset : {meta['dataset']['name']}")
    print(f"Binary best     : {meta['binary']['best_model']}")
    for n, r in meta["binary"]["results"].items():
        print(f"  {n:<20} acc={r['accuracy']:.4f} prec={r['precision']:.4f} rec={r['recall']:.4f} "
              f"f1={r['f1']:.4f} fpr={r['fpr']:.4f} train={r['train_time_s']:.1f}s")
    if meta["multiclass"]:
        print(f"Multiclass best : {meta['multiclass']['best_model']}")
        for n, r in meta["multiclass"]["results"].items():
            print(f"  {n:<20} acc={r['accuracy']:.4f} macroF1={r['f1']:.4f} train={r['train_time_s']:.1f}s")


if __name__ == "__main__":
    main()
