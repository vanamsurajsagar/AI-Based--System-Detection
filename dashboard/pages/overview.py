"""Page 1 - Overview (all numbers come from the SQLite database)."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from config import settings
from dashboard import state, theme


def render() -> None:
    st.title("🛡️ Security Overview")
    db, meta = state.get_db(), state.get_metadata()
    theme.synthetic_warning(meta)
    stats = db.get_overview_stats()
    c = st.columns(5)
    with c[0]: theme.kpi("Analyses run", f"{stats['analyses']:,}")
    with c[1]: theme.kpi("Flows analysed", f"{stats['total']:,}")
    with c[2]: theme.kpi("Normal", f"{stats['normal']:,}", "good")
    with c[3]: theme.kpi("Malicious", f"{stats['malicious']:,}", "bad")
    with c[4]: theme.kpi("Open alerts", f"{stats['open_alerts']:,}", "warn")
    if stats["analyses"] == 0:
        st.info("No analyses yet. Go to **Dataset Upload**, load a CSV, then run **Intrusion Detection**.")
    else:
        left, right = st.columns(2)
        dist = db.get_attack_distribution()
        attacks = dist[dist["attack_type"] != settings.BENIGN_LABEL]
        with left:
            if attacks.empty:
                st.success("No attacks recorded so far.")
            else:
                theme.show_chart(px.pie(attacks, names="attack_type", values="count", hole=0.45,
                                        title="Attack distribution (all analyses)"))
        with right:
            tl = db.get_timeline().melt(id_vars=["id", "created_at", "source"],
                                        value_vars=["normal_count", "malicious_count"],
                                        var_name="class", value_name="flows")
            theme.show_chart(px.bar(tl, x="created_at", y="flows", color="class", title="Detection timeline",
                                    color_discrete_map={"normal_count": "#3fb950", "malicious_count": "#f85149"},
                                    hover_data=["source"]))
        st.subheader("Latest alerts")
        alerts = db.get_alerts(limit=8)
        theme.show_table(alerts[["created_at", "attack_type", "severity", "flow_count", "status"]]
                         if not alerts.empty else alerts)
    if meta:
        st.caption(f"Deployed models - binary: **{meta['binary']['best_model']}**, multiclass: "
                   f"**{(meta.get('multiclass') or {}).get('best_model', 'n/a')}** | dataset: {meta['dataset']['name']}")
