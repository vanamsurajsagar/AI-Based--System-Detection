import pandas as pd
import pytest

from config import settings
from src.alerts.alerts import build_alerts, severity_for
from src.reporting.report import build_csv_report, build_pdf_report, load_metadata


@pytest.mark.parametrize("attack,conf,expected", [
    ("DDoS", 0.99, "CRITICAL"), ("DoS", 0.99, "HIGH"), ("Brute Force", 0.99, "MEDIUM"), ("PortScan", 0.99, "LOW"),
    ("DDoS", 0.3, "HIGH"),            # R2 lowers one level
    ("PortScan", 0.3, "LOW"),         # cannot go below LOW
    ("Mystery", 0.99, "MEDIUM"),      # unknown family default
    ("DoS", None, "HIGH"),            # no confidence available
    ("DoS", float("nan"), "HIGH"),
])
def test_severity_rules(attack, conf, expected):
    assert severity_for(attack, conf) == expected


def _res(n, attack="DoS", conf=0.9):
    return pd.DataFrame({"predicted_class": ["Attack"] * n, "attack_type": [attack] * n,
                         "confidence": [conf] * n, "severity": [severity_for(attack, conf)] * n})


def test_volume_escalation_r3():
    small = build_alerts(_res(settings.VOLUME_ESCALATION_THRESHOLD - 1))[0]
    big = build_alerts(_res(settings.VOLUME_ESCALATION_THRESHOLD))[0]
    assert small["severity"] == "HIGH" and big["severity"] == "CRITICAL"
    assert big["flow_count"] == settings.VOLUME_ESCALATION_THRESHOLD and big["recommendation"]


def test_no_attacks_no_alerts_and_sorted():
    assert build_alerts(pd.DataFrame({"predicted_class": ["Normal"], "attack_type": ["BENIGN"],
                                      "confidence": [0.9], "severity": ["INFO"]})) == []
    mixed = pd.concat([_res(3, "PortScan"), _res(3, "DDoS")], ignore_index=True)
    assert [a["attack_type"] for a in build_alerts(mixed)] == ["DDoS", "PortScan"]


def test_reports(engine, unseen_flows, db, models_dir):
    out = engine.analyze(unseen_flows, "x<b>.csv", db=db)
    pdf = build_pdf_report(db, out.analysis_id, load_metadata(models_dir))
    assert pdf.startswith(b"%PDF") and len(pdf) > 3000
    csv = build_csv_report(db, out.analysis_id).decode()
    assert csv.splitlines()[0].startswith("id,analysis_id") and len(csv.splitlines()) == out.summary["total"] + 1
    with pytest.raises(ValueError):
        build_pdf_report(db, 12345)
