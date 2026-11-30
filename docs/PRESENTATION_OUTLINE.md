# Presentation outline (14 slides, about 10 minutes)

1. **Title** - project name, your name, guide, date.
2. **Introduction** - what an IDS is; network flows; why ML.
3. **Problem statement** - signature IDS misses new attacks; manual analysis does not scale.
4. **Objectives** - the seven objectives from the report.
5. **Existing vs proposed system** - signature/anomaly/manual vs supervised ML + dashboard (small comparison table).
6. **Architecture** - diagram from `docs/ARCHITECTURE.md` (system architecture).
7. **Dataset** - CIC-IDS2017: source, 78 features, attack families, preprocessing steps (clean, no-leakage split, imbalance).
8. **Algorithms** - the six models in one line each; selection by F1, not accuracy.
9. **Implementation** - modules: preprocessing, trainer, detection engine, alerts, SQLite, reports; two-stage detection.
10. **Dashboard** - screenshots of Overview, Detection, Alerts.
11. **Results** - model comparison table/chart and confusion matrix *from your real run* (RESULTS.md); highlight F1, FPR, FNR.
12. **Advantages and limitations** - CPU-only, explainable alerts, tests / file-based, benchmark data, FP/FN.
13. **Future scope** - PCAP/live extraction, drift monitoring, SHAP, cross-dataset tests.
14. **Conclusion and Q&A** - one-sentence summary and thanks.
