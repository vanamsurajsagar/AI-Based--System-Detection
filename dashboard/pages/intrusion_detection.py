"""Page 4 - Intrusion Detection: run the models on the loaded dataset and store results in SQLite."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from dashboard import state, theme
from src.alerts.alerts import SEVERITY_ORDER
from src.data_processing.validation import ValidationError


def render() -> None:
    st.title("🔍 AI Intrusion Detection")
    theme.synthetic_warning(state.get_metadata())
    df, name = state.get_upload()
    engine = state.get_engine()
    if engine is None:
        return
    if df is None:
        st.info("Load a CSV on the **Dataset Upload** page first.")
        return
    st.write(f"Dataset: **{name}** ({len(df):,} rows) | binary model: **{engine.binary_name}** | "
             f"family model: **{engine.multiclass_name or 'n/a'}**")
    if st.button("Run detection", type="primary"):
        try:
            with st.spinner("Analysing flows..."):
                st.session_state["last_result"] = engine.analyze(df, source=name, db=state.get_db())
        except ValidationError as exc:
            st.error(str(exc))
            return
        except Exception:
            st.error("Detection failed unexpectedly; see logs/ids.log.")
            raise
    res = state.get_last_result()
    if res is None:
        return
    s = res.summary
    c = st.columns(4)
    with c[0]: theme.kpi("Flows analysed", f"{s['total']:,}")
    with c[1]: theme.kpi("Normal", f"{s['normal']:,}", "good")
    with c[2]: theme.kpi("Malicious", f"{s['malicious']:,}", "bad")
    with c[3]: theme.kpi("Rejected rows", f"{s['invalid_rows']:,}", "warn")
    st.caption(f"Saved as analysis #{s['analysis_id']} | prediction time {s['predict_seconds']:.3f}s | "
               f"mean confidence {'n/a' if s['avg_confidence'] is None else format(s['avg_confidence'], '.1%')}")
    if "ground_truth" in s:
        g = s["ground_truth"]
        st.info(f"The file contained labels. Binary agreement with labels: **{g['binary_accuracy']:.2%}** "
                f"(missed attacks: {g['missed_attacks']}, false alarms: {g['false_alarms']}).")
    if res.alerts:
        st.subheader("Alerts generated")
        for a in res.alerts:
            st.warning(f"**{a['severity']}** - {a['attack_type']} ({a['flow_count']} flows). {a['explanation']} "
                       f"Recommended: {a['recommendation']}")
    else:
        st.success("No malicious flows detected.")
    r = res.results
    f1, f2 = st.columns(2)
    cls = f1.multiselect("Class", ["Normal", "Attack"], default=["Normal", "Attack"])
    sev = f2.multiselect("Severity", ["INFO"] + SEVERITY_ORDER, default=["INFO"] + SEVERITY_ORDER)
    view = r[r["predicted_class"].isin(cls) & r["severity"].isin(sev)]
    st.caption(f"Showing first 1,000 of {len(view):,} matching flows")
    theme.show_table(view.head(1000), height=380)
    theme.show_chart(px.histogram(r.dropna(subset=["confidence"]), x="confidence", color="predicted_class",
                                  nbins=30, title="Prediction confidence"))
