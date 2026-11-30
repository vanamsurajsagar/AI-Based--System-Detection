"""Page 5 - Attack Classification: family breakdown of the last analysis + multiclass model quality."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import settings
from dashboard import state, theme


def render() -> None:
    st.title("🎯 Attack Classification")
    meta = state.get_metadata()
    theme.synthetic_warning(meta)
    res = state.get_last_result()
    if res is None:
        st.info("Run **Intrusion Detection** first to see the attack-family breakdown of your data.")
    else:
        att = res.results[res.results["predicted_class"] == "Attack"]
        if att.empty:
            st.success("The last analysis found no attacks.")
        else:
            grp = att.groupby("attack_type").agg(flows=("attack_type", "size"),
                                                 mean_family_confidence=("family_confidence", "mean")).reset_index()
            c1, c2 = st.columns(2)
            with c1:
                theme.show_chart(px.bar(grp, x="attack_type", y="flows", color="attack_type",
                                        title="Detected attack families (last analysis)"))
            with c2:
                sev = att.groupby(["attack_type", "severity"]).size().reset_index(name="flows")
                theme.show_chart(px.bar(sev, x="attack_type", y="flows", color="severity",
                                        color_discrete_map=theme.SEVERITY_COLORS, title="Severity per family"))
            theme.show_table(grp)
    mc = (meta or {}).get("multiclass")
    if not mc:
        st.warning("No multiclass model is available (too few attack classes in the training data).")
        return
    best = mc["best_model"]
    r = mc["results"][best]
    st.subheader(f"Family classifier quality - {best} (held-out test set)")
    theme.show_chart(theme.confusion_fig(r["confusion_matrix"], r["labels"], "Multiclass confusion matrix"), 460)
    per = pd.DataFrame(r["per_class"]).T.reset_index().rename(columns={"index": "class"})
    theme.show_table(per[per["class"].isin(mc["classes"])][["class", "precision", "recall", "f1-score", "support"]])
    if mc.get("dropped_classes"):
        st.caption(f"Classes too rare for multiclass training (< {settings.MIN_CLASS_SAMPLES} train samples): "
                   f"{', '.join(mc['dropped_classes'])}. Flows of those families are only caught by the binary model.")
    imp = (meta or {}).get("feature_importance")
    if imp:
        d = pd.DataFrame(imp).head(15).iloc[::-1]
        theme.show_chart(px.bar(d, x="importance", y="feature", orientation="h",
                                title="Top features (Random Forest importance, binary task)"), 440)
