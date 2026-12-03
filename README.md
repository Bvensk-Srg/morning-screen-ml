# Morning Screen ML: Arçelik dealer sales dashboard

A Streamlit "morning screen" for dealer-store staff, built on a **synthetic** dataset, with two ML models:
- an **early-warning model**: on day 15, who will finish the month below 80% of target?
- **store segmentation**: K-Means store segments, each with a recommended bundle or action.

> All data is synthetic. Stores, people, models and prices are invented and are not real Arçelik figures.

## Run the dashboard

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py          # http://localhost:8501
```

The app has six pages:

| Page | Shows |
|---|---|
| Morning Screen | KPI cards, the early-warning list and charts |
| Staff | Sortable staff table with the phase-1 flag and the mid-month risk |
| Staff detail | One staff member's performance |
| Compare vs rival | Our model next to its matched rival, with price-gap flags |
| Segments | The store segments and their recommended actions |
| Model | The early-warning model vs the phase-1 rule on held-out months |

Set `APP_PASSWORD` (as an environment variable, or a Streamlit secret) to require a password.

## Regenerate the data and models

```bash
.venv/bin/pip install -r requirements-models.txt
.venv/bin/python generate_data.py              # synthetic data with built-in, learnable relationships
.venv/bin/python models/early_warning.py       # -> data/predictions.csv, data/risk_scores.csv, models/output/
.venv/bin/python models/store_segments.py      # -> data/store_segments.csv, models/output/
```

`generate_data.py` writes to `~/Desktop/449 Files` by default. Set `ARCELIK_DATA_DIR=data` to write into this repo instead. The app finds the CSVs either way.

## What's where

| Path | Contents |
|---|---|
| `app.py` | The Streamlit dashboard |
| `generate_data.py` | Synthetic data generator (24 stores, 90 staff, 14 months) |
| `data/` | The CSVs; `data/README.md` documents every column and the built-in relationships R1–R7 |
| `models/early_warning.py` | Day-15 risk model: time split, logistic regression vs gradient boosting, cost-based threshold |
| `models/store_segments.py` | K-Means store segmentation with elbow and silhouette charts |
| `models/output/` | Charts, reports and the result files the dashboard reads |
| `MODEL_NOTE.md` / `.pdf` | One-page summary of the models, results and limits |
| `build_excel.py`, `build_html.py` | Export the data to Excel, or the dashboard to a standalone HTML file |
