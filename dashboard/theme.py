"""Dark cybersecurity theme + the only place that touches Streamlit/Plotly display APIs."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SEVERITY_COLORS = {"LOW": "#3fb950", "MEDIUM": "#d29922", "HIGH": "#f0883e", "CRITICAL": "#f85149", "INFO": "#58a6ff"}
PALETTE = ["#00d4ff", "#f85149", "#d29922", "#3fb950", "#bc8cff", "#f0883e", "#58a6ff", "#ff7b72"]

_CSS = """
<style>
.block-container {padding-top: 1.5rem;}
h1, h2, h3 {letter-spacing: .3px;}
.kpi {background: linear-gradient(135deg,#111a2e,#16233d); border:1px solid #1f3355; border-left:4px solid #00d4ff;
      border-radius:10px; padding:14px 16px;}
.kpi .v {font-size:1.9rem; font-weight:700; color:#e6edf7; line-height:1.1;}
.kpi .l {font-size:.78rem; color:#8aa0c2; text-transform:uppercase; letter-spacing:1px;}
.kpi.bad {border-left-color:#f85149;} .kpi.good {border-left-color:#3fb950;} .kpi.warn {border-left-color:#d29922;}
.banner {background:#3b2a07; border:1px solid #d29922; color:#f2cc60; padding:10px 14px; border-radius:8px; margin-bottom:12px;}
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def kpi(label: str, value: object, tone: str = "") -> None:
    st.markdown(f'<div class="kpi {tone}"><div class="l">{label}</div><div class="v">{value}</div></div>',
                unsafe_allow_html=True)


def banner(text: str) -> None:
    st.markdown(f'<div class="banner">{text}</div>', unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,26,46,.6)",
                      height=height, margin=dict(l=10, r=10, t=40, b=10), colorway=PALETTE)
    return fig


def show_chart(fig: go.Figure, height: int = 380) -> None:
    st.plotly_chart(style_fig(fig, height), width="stretch")


def show_table(df: pd.DataFrame, height: int | None = None) -> None:
    kwargs = {
        "width": "stretch",
        "hide_index": True,
    }

    if height is not None:
        kwargs["height"] = height

    st.dataframe(df, **kwargs)


def confusion_fig(cm: list[list[int]], labels: list[str], title: str = "Confusion matrix") -> go.Figure:
    fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale="Blues", text=cm, texttemplate="%{text}",
                               showscale=False))
    fig.update_layout(title=title, xaxis_title="Predicted", yaxis_title="Actual")
    fig.update_yaxes(autorange="reversed")
    return fig


def synthetic_warning(metadata: dict | None) -> None:
    if metadata and metadata.get("dataset", {}).get("is_synthetic"):
        banner("The loaded models were trained on <b>SYNTHETIC</b> data (pipeline test). Numbers are not real-world "
               "performance. Train on CIC-IDS2017 for genuine results.")
