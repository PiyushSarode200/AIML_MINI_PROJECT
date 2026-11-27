# Institutional Integration & Transferability Guide

## 1. Authorized Institutional Integration Pathways
To connect this platform to real-world academic systems (Student Information Systems, Academic ERP, LMS, Examination Records), institutional data exports must conform to the canonical schema in `dataset/data_dictionary.json` via validated CSV/XLSX import interfaces (`/api/models/predict/batch` or `/api/dataset/upload`).

## 2. Schema Mapping Requirements (Example: Indian Higher Education Institution)
The UCI benchmark dataset originates from a Portuguese polytechnic institution. Direct zero-shot deployment on an Indian engineering institution (e.g., MIT Academy of Engineering) without recalibration is **scientifically invalid** due to structural differences:

| Canonical UCI Attribute | Portuguese Benchmark Scale | Institutional Mapping Requirement |
| :--- | :--- | :--- |
| `Admission grade` | 0–200 | Normalize JEE/MHT-CET percentiles or 12th board scores strictly via local institutional validation (do not simply multiply by 2 without cohort calibration). |
| `Curricular units X sem (grade)` | 0–20 | Convert 10-point SGPA/CGPA or 100-point percentage only after verifying local passing thresholds (4.0/10 or 40% vs 10.0/20). |
| `Course` | Portuguese degree IDs (`33`..`9991`) | Map local degree program codes (`B.Tech CSE`, `ECE`, `Mechanical`, etc.) and re-fit `OneHotEncoder` on local cohort records. |
| `Tuition fees up to date` | Binary `0/1` | Export from Bursar/ERP fee clearance ledger at semester census dates. |
| `Unemployment rate / GDP` | Portugal regional macro stats | Substitute Indian state/national macro figures or omit during local retraining. |

## 3. Mandatory Pre-Deployment Local Validation Protocol
1. Collect at least 2–3 historical graduated/discontinued institutional cohorts (anonymized).
2. Re-run `machine-learning/src/train_supervised.py` against the mapped local dataset (requiring explicit administrative approval).
3. Verify local Brier score calibration, Dropout Recall, and subgroup fairness parity across programs and demographics before enabling advisor alerts.
