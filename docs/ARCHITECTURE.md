# Architecture and UML diagrams (Mermaid - renders on GitHub / VS Code Mermaid extension)

## 1. System architecture
```mermaid
flowchart LR
  U[Analyst] --> D[Streamlit dashboard]
  D --> UP[Upload validation]
  UP --> E[Detection engine]
  M[(models/*.joblib + metadata.json)] --> E
  E --> BIN[Binary model: Normal vs Attack]
  BIN -->|attack| MUL[Family model]
  E --> AL[Alert rules R1-R3]
  E --> DB[(SQLite: analyses, detections, alerts, model_info)]
  DB --> D
  DB --> R[CSV / PDF reports]
  subgraph Offline training
    DS[CIC-IDS2017 CSVs] --> PRE[Clean, split, cap] --> TR[Train 6 algorithms] --> EV[Evaluate, select by F1] --> M
  end
```

## 2. Data-flow diagram (level 1)
```mermaid
flowchart TD
  A[Flow CSV] -->|1.0 Validate| B[Feature matrix]
  B -->|2.0 Preprocess + predict| C[Per-flow results]
  C -->|3.0 Apply alert rules| D[Alerts]
  C -->|4.0 Store| E[(SQLite)]
  D --> E
  E -->|5.0 Query / filter| F[Dashboard tables and charts]
  E -->|6.0 Generate| G[CSV / PDF report]
```

## 3. Use-case diagram
```mermaid
flowchart LR
  An((Analyst)) --- U1[Upload flow CSV]
  An --- U2[Run detection]
  An --- U3[View attack classification]
  An --- U4[Review / update alerts]
  An --- U5[Search detection history]
  An --- U6[Compare model performance]
  An --- U7[Download CSV / PDF report]
  Ad((Admin / student)) --- U8[Train models from CLI]
  U8 --- U6
```

## 4. Activity diagram (detection)
```mermaid
flowchart TD
  S([Start]) --> A[Upload CSV] --> B{Valid file?}
  B -- no --> X[Show error] --> S2([End])
  B -- yes --> C{All features present?}
  C -- no --> X
  C -- yes --> D[Coerce numerics, reject rows >50% invalid]
  D --> E[Pipeline: impute, log, scale] --> F[Binary prediction]
  F --> G{Attack?}
  G -- no --> H[Label BENIGN, severity INFO]
  G -- yes --> I[Family prediction] --> J[Severity R1,R2]
  H --> K[Aggregate alerts R3]
  J --> K --> L[Save to SQLite] --> M[Show results] --> S2
```

## 5. Sequence diagram
```mermaid
sequenceDiagram
  actor Analyst
  participant UI as Streamlit page
  participant Eng as DetectionEngine
  participant ML as sklearn pipelines
  participant DB as SQLite
  Analyst->>UI: Upload CSV, click Run
  UI->>Eng: analyze(df, source, db)
  Eng->>Eng: validate()
  Eng->>ML: binary.predict / predict_proba
  Eng->>ML: multiclass.predict_proba (attacks only)
  Eng->>Eng: severity_for(), build_alerts()
  Eng->>DB: create_analysis, insert_detections, insert_alerts
  Eng-->>UI: DetectionResult
  UI-->>Analyst: KPIs, alerts, table
```

## 6. ER diagram (matches src/database/db.py)
```mermaid
erDiagram
  analyses ||--o{ detections : has
  analyses ||--o{ alerts : raises
  analyses { int id PK  text created_at  text source  int total_records  int normal_count  int malicious_count  int invalid_rows  text binary_model  text multiclass_model }
  detections { int id PK  int analysis_id FK  int row_index  text src_ip  text dst_ip  text predicted_class  text attack_type  real confidence  text severity  text status }
  alerts { int id PK  int analysis_id FK  text attack_type  text severity  int flow_count  real avg_confidence  text explanation  text recommendation  text status }
  model_info { int id PK  text task  text model_name  text dataset  real accuracy  real f1  real fpr  real roc_auc  real train_time_s  text artifact_path }
```
