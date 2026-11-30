"""Page 2 - Network Traffic Analysis (exploration of the loaded dataset)."""
from __future__ import annotations

import numpy as np
import plotly.express as px
import streamlit as st

from dashboard import state, theme

MAX_POINTS = 20_000


def render() -> None:
    st.title("📊 Network Traffic Analysis")
    df, name = state.get_upload()
    if df is None:
        st.info("Load a CSV on the **Dataset Upload** page to explore it.")
        return
    work = df.sample(n=min(len(df), MAX_POINTS), random_state=1) if len(df) > MAX_POINTS else df
    st.caption(f"{name}: plotting {len(work):,} of {len(df):,} rows")
    res = state.get_last_result()
    color = None
    if res is not None and res.summary["source"] == name:
        pred = res.results.set_index("row_index")["predicted_class"]
        work = work.assign(Predicted=work.index.map(pred))
        color = "Predicted"
    num = [c for c in work.select_dtypes(include=[np.number]).columns]
    port = next((c for c in work.columns if str(c).strip().lower() == "destination port"), None)
    t1, t2, t3 = st.tabs(["Feature distribution", "Top destination ports", "Correlation"])
    with t1:
        feat = st.selectbox("Feature", num)
        log_x = st.checkbox("Log scale", value=True)
        data = work[np.isfinite(work[feat])] if feat else work
        theme.show_chart(px.histogram(data, x=feat, color=color, nbins=60, log_x=bool(log_x and (data[feat] > 0).all()),
                                      barmode="overlay", title=f"Distribution of {feat}"))
    with t2:
        if port:
            top = work[port].value_counts().head(15).reset_index()
            top.columns = ["port", "flows"]
            top["port"] = top["port"].astype(str)
            theme.show_chart(px.bar(top, x="port", y="flows", title="Most frequent destination ports"))
        else:
            st.info("No 'Destination Port' column in this file.")
    with t3:
        picks = st.multiselect("Features (max 15)", num, default=num[:10], max_selections=15)
        if len(picks) >= 2:
            corr = work[picks].replace([np.inf, -np.inf], np.nan).corr()
            theme.show_chart(px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                       title="Pearson correlation"), height=520)
