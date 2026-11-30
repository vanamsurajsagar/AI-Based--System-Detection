# Demonstration script (about 8 minutes)

**Before the demo** (do once, not in front of the professor): train on real CIC-IDS2017 (`--sample-frac 0.3` is fine),
run `python -m src.reporting.results_md`, run `streamlit run app.py`, and take the screenshots listed in the report.
Keep one *held-out slice* of real data as a CSV for the live upload (e.g. `data\processed\demo_flows.csv`, written by training).

1. **(1 min) Problem.** "Signature IDS misses new attacks; I train ML models on labelled flows to detect and classify them."
2. **(1 min) Overview page.** Show KPIs (empty at first - they come from SQLite, not hard-coded).
3. **(1 min) Model Performance.** Six algorithms, real metrics. Point at F1, FPR, FNR and training time; say the deployed
   model was chosen by F1, not accuracy. Show the confusion matrix and what a false positive/negative means.
4. **(1 min) Dataset Upload.** Upload the demo CSV. Show the schema check ("all N features present"), missing/inf counts.
   Optionally upload a CSV with a column removed to show the clear rejection message.
5. **(2 min) Intrusion Detection.** Run. Show KPIs, alerts with severity + recommended action, results table filters, confidence.
   If the file has labels, read the agreement line and discuss missed attacks/false alarms honestly.
6. **(1 min) Attack Classification + Traffic Analysis.** Family bar chart, per-class precision/recall, top features.
7. **(1 min) Alerts, History, Reports.** Acknowledge an alert, search an IP in History, download the PDF and CSV.
8. **(30 s) Limitations and future work.** File-based not live; 2017 lab data; no auto-blocking by design; next: PCAP via CICFlowMeter, drift monitoring.

Likely tough question: *"Does it work on real networks?"* - Answer: not proven; CIC-IDS2017 is a benchmark, performance on other
traffic needs retraining and validation.
