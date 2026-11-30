import pandas as pd
import pytest

from src.reporting.csv_safety import sanitize_dataframe


def _results():
    return pd.DataFrame({
        "row_index": [0, 1, 2], "src_ip": ["10.0.0.1", "10.0.0.2", None], "dst_ip": ["8.8.8.8", "8.8.4.4", None],
        "predicted_class": ["Attack", "Normal", "Attack"], "attack_type": ["DoS", "BENIGN", "PortScan"],
        "confidence": [0.9, float("nan"), 0.7], "severity": ["HIGH", "INFO", "LOW"],
        "status": ["FLAGGED", "CLEAR", "FLAGGED"]})


def test_schema_and_overview_empty(db):
    assert db.get_overview_stats() == {"analyses": 0, "total": 0, "normal": 0, "malicious": 0, "open_alerts": 0}


def test_insert_and_read(db):
    aid = db.create_analysis("a.csv", 3, 1, 2, 0, "RF", "RF")
    assert db.insert_detections(aid, _results()) == 3
    d = db.get_detections(analysis_id=aid)
    assert len(d) == 3 and d["confidence"].isna().sum() == 1
    assert db.get_overview_stats()["total"] == 3


def test_filters_and_search(db):
    aid = db.create_analysis("a.csv", 3, 1, 2)
    db.insert_detections(aid, _results())
    assert len(db.get_detections(predicted_class="Attack")) == 2
    assert len(db.get_detections(severity="HIGH")) == 1
    assert len(db.get_detections(attack_type="PortScan")) == 1
    assert len(db.get_detections(search="8.8.4")) == 1
    assert len(db.get_detections(search="dos")) == 1
    assert len(db.get_detections(start_date="2999-01-01")) == 0
    assert len(db.get_detections(end_date="2000-01-01")) == 0


def test_search_wildcards_are_literal_and_sql_injection_is_inert(db):
    aid = db.create_analysis("a.csv", 3, 1, 2)
    db.insert_detections(aid, _results())
    assert len(db.get_detections(search="%")) == 0
    assert len(db.get_detections(search="'; DROP TABLE detections; --")) == 0
    assert len(db.get_detections()) == 3   # table still exists


def test_alerts_and_status_update(db):
    aid = db.create_analysis("a.csv", 3, 1, 2)
    db.insert_alerts(aid, [{"created_at": "2026-01-01T00:00:00+00:00", "attack_type": "DoS", "severity": "HIGH",
                            "flow_count": 5, "avg_confidence": 0.9, "explanation": "e", "recommendation": "r"}])
    assert db.get_overview_stats()["open_alerts"] == 1
    db.update_alert_status(1, "RESOLVED")
    assert db.get_overview_stats()["open_alerts"] == 0
    assert len(db.get_alerts(status="RESOLVED")) == 1
    with pytest.raises(ValueError):
        db.update_alert_status(1, "HACKED")


def test_foreign_key_enforced(db):
    with pytest.raises(Exception):
        db.insert_detections(999, _results())


def test_export_csv_blocks_formula_injection(db, tmp_path):
    aid = db.create_analysis("a.csv", 1, 0, 1)
    r = _results().iloc[[0]].assign(src_ip="=HYPERLINK(\"http://evil\")")
    db.insert_detections(aid, r)
    out = db.export_detections_csv(tmp_path / "o.csv", analysis_id=aid)
    text = out.read_text()
    assert "'=HYPERLINK" in text and ",=HYPERLINK" not in text


def test_sanitize_leaves_numbers():
    df = pd.DataFrame({"n": [-1, 2], "s": ["-cmd", "ok"]})
    out = sanitize_dataframe(df)
    assert out["n"].tolist() == [-1, 2] and out["s"].tolist() == ["'-cmd", "ok"]


def test_model_info(db):
    db.insert_model_info("binary", "RF", "ds", {"accuracy": .9, "f1": .8, "fpr": .1, "roc_auc": .95, "train_time_s": 1.0}, "p")
    assert db.get_model_info().iloc[0]["model_name"] == "RF"
