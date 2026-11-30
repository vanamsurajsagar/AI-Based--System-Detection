"""Page 8 - Model Performance (read from models/metadata.json produced by real training runs)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import state, theme


def _table(results: dict, binary: bool) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        row = {"Model": name, "Accuracy": r["accuracy"], "Precision": r["precision"], "Recall": r["recall"],
               "F1": r["f1"], "ROC-AUC": r.get("roc_auc"), "Train time (s)": r["train_time_s"],
               "Predict time (s)": r["predict_time_s"], "Train rows": r["train_rows_used"]}
        if binary:
            row["FPR"], row["FNR"] = r["fpr"], r["fnr"]
        if "cv_score_mean" in r:
            row["CV score"] = r["cv_score_mean"]
        rows.append(row)
    return pd.DataFrame(rows)


def _section(block: dict, binary: bool) -> None:
    results = block["results"]
    df = _table(results, binary)
    st.write(f"Deployed model: **{block['best_model']}** - rule: {block['selection_rule']}")
    theme.show_table(df.style.format({c: "{:.4f}" for c in df.columns if c not in ("Model", "Train rows")},
                                     na_rep="n/a"))
    long = df.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1"], var_name="metric")
    theme.show_chart(px.bar(long, x="Model", y="value", color="metric", barmode="group",
                            title="Metric comparison").update_yaxes(range=[0, 1.02]))
    c1, c2 = st.columns(2)
    with c1:
        theme.show_chart(px.bar(df, x="Model", y="Train time (s)", title="Training time"))
    with c2:
        if binary:
            theme.show_chart(px.bar(df, x="Model", y=["FPR", "FNR"], barmode="group",
                                    title="False-positive / false-negative rate"))
    pick = st.selectbox("Confusion matrix for", list(results), index=list(results).index(block["best_model"]),
                        key=f"cm_{binary}")
    r = results[pick]
    theme.show_chart(theme.confusion_fig(r["confusion_matrix"], r["labels"], f"{pick}: confusion matrix"), 440)


def render() -> None:
    st.title("📈 Model Performance")
    meta = state.get_metadata()
    if not meta:
        st.warning("No trained models yet. Run: `python -m src.model_training.trainer --data-dir data/raw`")
        return
    theme.synthetic_warning(meta)
    d = meta["dataset"]
    c = st.columns(4)
    with c[0]: theme.kpi("Clean rows", f"{d['rows_clean']:,}")
    with c[1]: theme.kpi("Features", len(meta["feature_columns"]))
    with c[2]: theme.kpi("Test rows", f"{meta['split']['test_rows']:,}")
    with c[3]: theme.kpi("Trained (UTC)", meta["trained_at"][:16].replace("T", " "))
    st.caption(f"Dataset: {d['name']}")
    tabs = st.tabs(["Binary: Normal vs Attack", "Multiclass: attack family"])
    with tabs[0]:
        _section(meta["binary"], True)
    with tabs[1]:
        if meta.get("multiclass"):
            _section(meta["multiclass"], False)
        else:
            st.info("Multiclass model not trained.")
    with st.expander("Why accuracy alone is not enough"):
        st.write("Attacks are usually a minority of traffic, so a model can score high accuracy while missing "
                 "attacks. A **false negative** is an undetected intrusion; a **false positive** is a false alarm "
                 "that wastes analyst time. F1, recall, FPR and FNR expose both.")
