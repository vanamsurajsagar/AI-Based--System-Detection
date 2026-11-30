"""Transparent, rule-based alert severity and alert aggregation.

Rules (also shown in the dashboard):
  R1  Base severity comes from the attack family (BASE_SEVERITY); unknown families -> MEDIUM.
  R2  If prediction confidence < LOW_CONFIDENCE_THRESHOLD, severity is lowered one level.
  R3  When >= VOLUME_ESCALATION_THRESHOLD flows of one family occur in one analysis,
      the aggregated alert is raised one level.
The system only RECOMMENDS actions; it never blocks traffic or edits firewall rules.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from config import settings

SEVERITY_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

BASE_SEVERITY = {
    "PortScan": "LOW",
    "Brute Force": "MEDIUM",
    "Web Attack": "HIGH",
    "DoS": "HIGH",
    "Bot": "HIGH",
    "DDoS": "CRITICAL",
    "Infiltration": "CRITICAL",
    "Heartbleed": "CRITICAL",
    "Unclassified Attack": "MEDIUM",
}

RECOMMENDATIONS = {
    "PortScan": "Review firewall logs for the scanning source; restrict exposed ports and consider rate limiting.",
    "Brute Force": "Enforce account lockout/MFA, review authentication logs, and restrict FTP/SSH to trusted networks.",
    "Web Attack": "Inspect web server logs, patch the application, and consider a web application firewall (WAF).",
    "DoS": "Check service load, enable rate limiting, and contact the network team to filter the offending source.",
    "Bot": "Isolate the suspected host for investigation, scan for malware and review outbound connections.",
    "DDoS": "Escalate to the network/ISP team, enable upstream DDoS mitigation and monitor service availability.",
    "Infiltration": "Treat the host as potentially compromised: isolate it, collect forensics and rotate credentials.",
    "Heartbleed": "Patch OpenSSL immediately, revoke and reissue certificates and rotate secrets.",
    "Unclassified Attack": "Flagged as malicious but family unknown; analyst should review the flows manually.",
}

ALERT_RULES = [
    "R1: Base severity is set by attack family (PortScan=LOW, Brute Force=MEDIUM, DoS/Web Attack/Bot=HIGH, "
    "DDoS/Infiltration/Heartbleed=CRITICAL, unknown=MEDIUM).",
    f"R2: Confidence below {settings.LOW_CONFIDENCE_THRESHOLD:.0%} lowers severity by one level.",
    f"R3: {settings.VOLUME_ESCALATION_THRESHOLD}+ flows of one family in one analysis raise the alert by one level.",
]


def _shift(level: str, delta: int) -> str:
    idx = SEVERITY_ORDER.index(level) + delta
    return SEVERITY_ORDER[max(0, min(len(SEVERITY_ORDER) - 1, idx))]


def severity_for(attack_type: str, confidence: float | None) -> str:
    """Apply rules R1 and R2 to a single flow."""
    level = BASE_SEVERITY.get(attack_type, "MEDIUM")
    if confidence is not None and not (isinstance(confidence, float) and math.isnan(confidence)):
        if confidence < settings.LOW_CONFIDENCE_THRESHOLD:
            level = _shift(level, -1)
    return level


def build_alerts(results: pd.DataFrame, model_name: str = "model") -> list[dict[str, Any]]:
    """Aggregate per-flow detections into one alert per attack family (rule R3 applied)."""
    attacks = results[results["predicted_class"] == "Attack"]
    alerts: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for attack_type, grp in attacks.groupby("attack_type"):
        count = int(len(grp))
        worst = max(grp["severity"], key=SEVERITY_ORDER.index)
        severity = worst
        escalated = count >= settings.VOLUME_ESCALATION_THRESHOLD
        if escalated:
            severity = _shift(severity, +1)
        conf = grp["confidence"].dropna()
        avg_conf = float(conf.mean()) if len(conf) else None
        explanation = (f"{count} flow(s) classified as {attack_type} by {model_name}"
                       + (f" (avg confidence {avg_conf:.1%})" if avg_conf is not None else "")
                       + ("; volume rule R3 raised the severity." if escalated else "."))
        alerts.append({
            "created_at": now,
            "attack_type": str(attack_type),
            "severity": severity,
            "flow_count": count,
            "avg_confidence": avg_conf,
            "explanation": explanation,
            "recommendation": RECOMMENDATIONS.get(str(attack_type), RECOMMENDATIONS["Unclassified Attack"]),
        })
    alerts.sort(key=lambda a: SEVERITY_ORDER.index(a["severity"]), reverse=True)
    return alerts
