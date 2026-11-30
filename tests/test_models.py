import json

import joblib
import numpy as np

from src.model_training.trainer import BINARY_FILE, META_FILE, MULTI_FILE


def test_artifacts_written(models_dir):
    for f in (BINARY_FILE, MULTI_FILE, META_FILE):
        assert (models_dir / f).exists()


def test_all_six_models_compared_with_real_metrics(models_dir):
    meta = json.loads((models_dir / META_FILE).read_text())
    res = meta["binary"]["results"]
    assert set(res) == {"Logistic Regression", "Decision Tree", "Random Forest", "SVM", "KNN", "Gradient Boosting"}
    for r in res.values():
        assert 0 <= r["accuracy"] <= 1 and 0 <= r["f1"] <= 1 and 0 <= r["fpr"] <= 1
        assert np.sum(r["confusion_matrix"]) == r["test_rows"]
        tn, fp = r["confusion_matrix"][0]
        assert abs(r["fpr"] - fp / (fp + tn)) < 1e-9
        assert r["train_time_s"] >= 0


def test_selected_model_has_probabilities_and_best_f1(models_dir):
    meta = json.loads((models_dir / META_FILE).read_text())
    res = meta["binary"]["results"]
    best = meta["binary"]["best_model"]
    assert res[best]["has_probability"]
    assert res[best]["f1"] >= max(r["f1"] for r in res.values() if r["has_probability"]) - 1e-9


def test_saved_model_roundtrip_predicts(models_dir, unseen_flows):
    model = joblib.load(models_dir / BINARY_FILE)
    feats = json.loads((models_dir / META_FILE).read_text())["feature_columns"]
    X = unseen_flows[feats].replace([np.inf, -np.inf], np.nan)
    pred = model.predict(X)
    assert set(np.unique(pred)) <= {0, 1}
    assert len(pred) == len(X)


def test_metadata_feature_columns_have_no_identifiers(models_dir):
    feats = json.loads((models_dir / META_FILE).read_text())["feature_columns"]
    assert not {"Source IP", "Destination IP", "Label"} & set(feats)
