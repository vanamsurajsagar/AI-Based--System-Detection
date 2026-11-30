# AI-Based Intelligent Intrusion Detection System Using Machine Learning (AI-IDS)

A defensive, file-based IDS: it classifies **network flows** (CIC-IDS2017 feature format) as Normal or Attack,
names the attack family, raises rule-based alerts, stores everything in SQLite and produces CSV/PDF reports,
all through a dark Streamlit + Plotly dashboard.

> **Honesty note.** It analyses uploaded flow CSVs. It is **not** a live packet sniffer, does **not** analyse PCAPs
> and never blocks traffic. The bundled `models/` were trained on **synthetic** data to test the pipeline;
> train on real CIC-IDS2017 (below) before reporting any performance numbers.

## 1. Windows 11 setup (PowerShell)

Install Python 3.11-3.13 from python.org (tick "Add to PATH") and VS Code. Then, in the project folder:

```powershell
cd path\to\AI-Based-Intrusion-Detection-System
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass    # only if activation is blocked
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import sklearn, pandas, streamlit, plotly, reportlab; print('imports OK')"
```
Everything is CPU-based classical ML; the RTX 4060 is not needed.

## 2. Dataset (CIC-IDS2017)

Official page: https://www.unb.ca/cic/datasets/ids-2017.html (its download button points to
`http://cicresearch.ca/CICDataset/CIC-IDS-2017/`). Download **MachineLearningCSV.zip** (labelled flow CSVs, 78 features +
Label), unzip the eight `*.csv` files into `data\raw\`. Please cite: Sharafaldin, Habibi Lashkari, Ghorbani,
"Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.

## 3. Train

```powershell
# first, a fast trial on 30% of the rows (recommended on 16 GB RAM)
python -m src.model_training.trainer --data-dir data\raw --sample-frac 0.3
# full data, with 3-fold CV and Random-Forest tuning (slow)
python -m src.model_training.trainer --data-dir data\raw --cv 3 --tune
# pipeline smoke test WITHOUT the dataset (synthetic, never report these numbers)
python -m src.model_training.trainer --synthetic 40000 --cv 3
```
Outputs: `models\binary_model.joblib`, `models\multiclass_model.joblib`, `models\metadata.json`, `data\processed\demo_flows.csv`.
Useful flags: `--max-per-class`, `--max-test-rows` (lower them if training is slow; SVM/KNN already use <= 20,000 rows).
Then generate the results tables for your report: `python -m src.reporting.results_md` -> `docs\RESULTS.md`, `docs\PROJECT_REPORT_FINAL.md`.

## 4. Run the dashboard

```powershell
streamlit run app.py
```
Open http://localhost:8501 -> **Dataset Upload** -> upload a CSV (or "Load demo flows") -> **Intrusion Detection** -> Run.

## 5. Tests

```powershell
python -m pytest
```
Covers preprocessing, validation (empty/corrupt/oversized files), model training and metrics, the detection engine
(normal vs malicious, missing features, invalid values, unknown labels), SQLite (filters, injection safety, CSV-formula
safety), alert rules, CSV/PDF reports and dashboard page wiring.

## 6. Layout

```
app.py                      Streamlit entry
config/                     settings.py (paths, thresholds), logging_setup.py
src/data_processing/        loader (chunked CSV), preprocess, validation (uploads), synthetic (test data)
src/model_training/         pipeline (6 models), evaluate, trainer (CLI)
src/detection/engine.py     validate -> predict -> alerts -> SQLite
src/alerts/alerts.py        transparent severity rules R1-R3
src/database/db.py          SQLite layer (parameterised queries)
src/reporting/              report.py (CSV/PDF), csv_safety.py, results_md.py
dashboard/                  theme.py, state.py, pages/ (10 pages)
tests/                      pytest suite
docs/                       report, architecture, viva, slides, demo script, checklist
```

## 7. Design decisions

* **No leakage**: IP/port/timestamp identifiers dropped; duplicates removed *before* the split; imputer, log transform and
  scaler live inside the sklearn Pipeline, so they are fitted on training rows only and re-applied identically at inference.
* **Imbalance**: `class_weight="balanced"` where supported + per-class cap on the *training* split only; test set untouched.
* **Model choice** by F1 (ties: lower false-positive rate) among models with probability output - never by accuracy alone.
* **Two-stage detection**: binary model decides Normal/Attack; for flagged flows the family model picks the most likely
  *attack* family (BENIGN probability zeroed).
* **Alerts**: R1 family base severity, R2 low confidence lowers a level, R3 high volume raises a level. Recommendations only.
* **Safety**: upload extension/size/row/binary checks, parameterised SQL, LIKE-wildcard escaping, CSV formula-injection guard.

## 8. Known limitations

CIC-IDS2017 is lab traffic from 2017; real-network accuracy will differ (false positives/negatives). Input column names must
match the training features. No PCAP/live capture. Rare classes (e.g. Heartbleed) may be too small for the family model.
See `docs/CHECKLIST.md` for what is verified vs unverified.
