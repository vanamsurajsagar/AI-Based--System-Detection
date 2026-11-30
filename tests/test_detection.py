import numpy as np
import pandas as pd
import pytest

from src.data_processing.validation import ValidationError
from src.detection.engine import DetectionEngine, ModelNotFoundError


def test_missing_models_raise(tmp_path):
    with pytest.raises(ModelNotFoundError):
        DetectionEngine.load(tmp_path)


def test_corrupted_model_raises(tmp_path, models_dir):
    import shutil
    for f in models_dir.iterdir():
        shutil.copy(f, tmp_path / f.name)
    (tmp_path / "binary_model.joblib").write_bytes(b"not a model")
    with pytest.raises(ModelNotFoundError):
        DetectionEngine.load(tmp_path)


def test_predicts_both_classes_with_good_agreement(engine, unseen_flows):
    out = engine.analyze(unseen_flows, "unseen.csv")
    assert out.summary["normal"] > 0 and out.summary["malicious"] > 0
    assert out.summary["ground_truth"]["binary_accuracy"] > 0.9   # synthetic data is easily separable
    r = out.results
    assert set(r["predicted_class"]) == {"Normal", "Attack"}
    assert (r.loc[r["predicted_class"] == "Normal", "attack_type"] == "BENIGN").all()
    assert (r.loc[r["predicted_class"] == "Attack", "attack_type"] != "BENIGN").all()
    assert r["confidence"].between(0.5, 1.0).all()


def test_attack_types_are_known_families(engine, unseen_flows):
    out = engine.analyze(unseen_flows)
    known = set(engine.metadata["multiclass"]["classes"]) | {"Unclassified Attack"}
    assert set(out.summary["attack_distribution"]) <= known - {"BENIGN"}


def test_missing_feature_rejected(engine, unseen_flows):
    with pytest.raises(ValidationError, match="Flow Duration"):
        engine.analyze(unseen_flows.drop(columns=["Flow Duration"]))


def test_empty_frame_rejected(engine, unseen_flows):
    with pytest.raises(ValidationError):
        engine.analyze(unseen_flows.iloc[0:0])


def test_column_names_case_and_space_insensitive(engine, unseen_flows):
    df = unseen_flows.rename(columns={"Flow Duration": " flow duration "})
    assert engine.analyze(df).summary["total"] > 0


def test_extra_columns_ignored_and_labels_optional(engine, unseen_flows):
    df = unseen_flows.drop(columns=["Label"]).assign(Junk="x")
    out = engine.analyze(df)
    assert "ground_truth" not in out.summary and out.summary["total"] == len(df)


def test_invalid_rows_rejected_or_imputed(engine, unseen_flows):
    df = unseen_flows.copy()
    feats = engine.features
    df[feats] = df[feats].astype(object)
    df.loc[0, feats] = "garbage"          # fully invalid -> rejected
    df.loc[1, feats[0]] = np.inf          # single bad cell -> imputed
    out = engine.analyze(df)
    assert out.summary["invalid_rows"] == 1
    assert out.summary["total"] == len(df) - 1


def test_all_rows_invalid_rejected(engine, unseen_flows):
    df = unseen_flows.copy()
    df[engine.features] = "x"
    with pytest.raises(ValidationError):
        engine.analyze(df)


def test_unexpected_label_does_not_crash(engine, unseen_flows):
    df = unseen_flows.assign(Label="Totally New Attack")
    out = engine.analyze(df)
    assert out.summary["ground_truth"]["rows"] == len(df)


def test_analyze_persists_everything(engine, unseen_flows, db):
    out = engine.analyze(unseen_flows, "unseen.csv", db=db)
    assert out.analysis_id == 1
    assert len(db.get_detections(analysis_id=1, limit=100_000)) == out.summary["total"]
    assert len(db.get_alerts(analysis_id=1)) == len(out.alerts) > 0
    assert db.get_analysis(1)["malicious_count"] == out.summary["malicious"]


def test_single_row_prediction(engine, unseen_flows):
    out = engine.analyze(unseen_flows.iloc[[0]])
    assert out.summary["total"] == 1
