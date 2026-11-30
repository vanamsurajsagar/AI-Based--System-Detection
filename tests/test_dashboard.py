"""Dashboard tests.
1. Page-wiring test: runs every page's render() against stand-ins for streamlit/plotly (no UI needed).
2. AppTest: boots the real app with Streamlit's own test harness (skipped if Streamlit is not installed).
"""
from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock

import pytest

from config import settings

PAGES = ["overview", "dataset_upload", "intrusion_detection", "traffic_analysis", "attack_classification",
         "security_alerts", "detection_history", "model_performance", "reports", "about"]


@pytest.fixture()
def stub_env(monkeypatch, tmp_path, models_dir):
    st = MagicMock(name="streamlit")
    st.session_state = {}
    st.cache_resource = lambda f: f
    st.columns.side_effect = lambda n, *a, **k: [st for _ in range(n if isinstance(n, int) else len(n))]
    st.tabs.side_effect = lambda labels: [st for _ in labels]
    st.selectbox.side_effect = lambda label, options, index=0, **k: list(options)[index]
    st.multiselect.side_effect = lambda label, options, default=None, **k: default if default is not None else list(options)
    st.date_input.return_value = None
    st.text_input.return_value = ""
    st.slider.side_effect = lambda label, lo, hi, val, **k: val
    st.checkbox.return_value = True
    st.file_uploader.return_value = None
    st.button.return_value = True
    st.form_submit_button.return_value = True
    for name, mod in (("streamlit", st), ("plotly", MagicMock()), ("plotly.express", MagicMock()),
                      ("plotly.graph_objects", MagicMock())):
        monkeypatch.setitem(sys.modules, name, mod)
    for m in [m for m in sys.modules if m.startswith("dashboard")]:
        monkeypatch.delitem(sys.modules, m)
    from src.data_processing.synthetic import generate_synthetic_flows
    processed = tmp_path / "processed"
    processed.mkdir()
    generate_synthetic_flows(n=800, seed=5).to_csv(processed / "demo_flows.csv", index=False)
    monkeypatch.setattr(settings, "DATA_PROCESSED", processed)
    monkeypatch.setattr(settings, "MODELS_DIR", models_dir)
    monkeypatch.setattr(settings, "DB_PATH", tmp_path / "ui.db")
    yield st
    for m in [m for m in sys.modules if m.startswith("dashboard")]:
        sys.modules.pop(m, None)


def test_every_page_renders_end_to_end(stub_env):
    for name in PAGES:
        importlib.import_module(f"dashboard.pages.{name}").render()
    assert stub_env.session_state["last_result"].summary["total"] > 0
    stub_env.error.assert_not_called()


def test_pages_without_models_degrade_gracefully(stub_env, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "MODELS_DIR", tmp_path / "empty")
    for name in PAGES:
        importlib.import_module(f"dashboard.pages.{name}").render()


def test_real_streamlit_app_boots():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(settings.BASE_DIR / "app.py"), default_timeout=60).run()
    assert not at.exception
