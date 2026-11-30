# Feature checklist (verified in the build sandbox on Linux, Python 3.13, pandas 3.0, scikit-learn 1.9)

## Executed and verified
- [x] Cleaning (inf/NaN, identifiers, duplicates, label normalisation), leakage-safe split, class capping - unit tests
- [x] Training of 6 algorithms x 2 tasks, metrics, CV, model selection, save/load - run end to end (synthetic data, 40,000 flows, ~1 min on 2 vCPU)
- [x] Detection engine: validation, normal and attack predictions, family prediction, confidence, error cases - tests
- [x] SQLite storage, filters, search, date filter, CSV export, injection and formula-injection safety - tests
- [x] Alert rules R1-R3 - tests
- [x] CSV and PDF report generation (PDF opens with valid header; contents not visually inspected)
- [x] All 10 dashboard page `render()` functions run against stand-in streamlit/plotly modules with real engine/DB/report code
- [x] Performance: 200,000 uploaded rows analysed + stored in 2.9 s (peak 438 MB) on the sandbox
- [x] `python -m pytest`: 71 passed, 1 skipped (see below)

## NOT verified (please check on your Windows laptop)
- [ ] `streamlit run app.py` in a real browser - Streamlit/Plotly could not be installed in the sandbox (no network), so
      the real UI rendering, theme and Plotly figures are unverified. Targets Streamlit >= 1.50 (`width="stretch"` API).
      `tests/test_dashboard.py::test_real_streamlit_app_boots` will run (instead of skipping) once Streamlit is installed.
- [ ] Training on the **real CIC-IDS2017** CSVs (not downloadable in the sandbox): memory/time on 16 GB RAM, real metrics,
      class counts of rare attacks. Use `--sample-frac 0.3` first.
- [ ] Windows-specific behaviour (PowerShell activation, paths) - code uses pathlib, but untested on Windows.
- [ ] PDF visual layout in a PDF viewer.

## Not implemented (optional enhancements)
- PCAP analysis / live capture (needs CICFlowMeter or Zeek feature extraction + feature-name mapping)
- Deep learning, hyper-parameter search beyond Random Forest, SHAP explanations, authentication on the dashboard
