"""Page 3 - Dataset Upload: validate a CSV and compare its columns with the trained feature set."""
from __future__ import annotations

import numpy as np
import plotly.express as px
import streamlit as st

from config import settings
from dashboard import state, theme
from src.data_processing.preprocess import normalize_label
from src.data_processing.validation import ValidationError, parse_csv_bytes, safe_filename

DEMO = settings.DATA_PROCESSED / "demo_flows.csv"


def render() -> None:
    st.title("📤 Dataset Upload")
    st.caption(f"CSV only, max {settings.MAX_UPLOAD_MB} MB / {settings.MAX_UPLOAD_ROWS:,} rows. "
               "Columns must use CIC-IDS2017 feature names.")
    up = st.file_uploader("Upload network-flow CSV", type=["csv"])
    if up is not None and st.session_state.get("upload_name") != safe_filename(up.name):
        try:
            state.set_upload(parse_csv_bytes(up.getvalue(), up.name), safe_filename(up.name))
        except ValidationError as exc:
            st.error(str(exc))
    if DEMO.exists() and st.button("Load demo flows (created by the training script)"):
        try:
            state.set_upload(parse_csv_bytes(DEMO.read_bytes(), DEMO.name), DEMO.name)
        except ValidationError as exc:
            st.error(str(exc))

    df, name = state.get_upload()
    if df is None:
        st.info("No dataset loaded yet.")
        return
    st.success(f"Loaded **{name}**: {len(df):,} rows x {df.shape[1]} columns")
    engine = state.get_engine()
    if engine is not None:
        cols_lower = {str(c).strip().lower() for c in df.columns}
        missing = [f for f in engine.features if f.lower() not in cols_lower]
        if missing:
            st.error(f"{len(missing)} required feature(s) missing, e.g. {', '.join(missing[:6])}. "
                     "Detection will be refused until they are present.")
        else:
            st.success(f"All {len(engine.features)} required features are present.")
    num = df.select_dtypes(include=[np.number])
    c = st.columns(4)
    with c[0]: theme.kpi("Rows", f"{len(df):,}")
    with c[1]: theme.kpi("Columns", df.shape[1])
    with c[2]: theme.kpi("Missing cells", f"{int(df.isna().sum().sum()):,}", "warn")
    with c[3]: theme.kpi("Infinite cells", f"{int(np.isinf(num).sum().sum()):,}", "warn")
    lab = next((c for c in df.columns if str(c).strip().lower() == "label"), None)
    if lab:
        dist = df[lab].map(normalize_label).value_counts().reset_index()
        dist.columns = ["label", "count"]
        theme.show_chart(px.bar(dist, x="label", y="count", title="Labels present in the file "
                                "(ground truth; used only to score the detection, never for prediction)"))
    st.subheader("Preview")
    theme.show_table(df.head(50))
