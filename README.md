# Early Fraud Detection in Public Aid (Final)

This folder is a clean, versioned training protocol for detecting fraud risk in public aid
transactions. It runs end-to-end on real data (if you have it) or on a synthetic dataset that
matches the required schema. Every run saves a complete artifact set: data snapshots, models,
metrics, plots, logs, and audit recommendations.

## What This Includes

- Full pipeline: preprocessing -> anomaly detection -> supervised classification -> clustering ->
  graph analysis -> recommendations -> visualizations.
- Versioned runs: each model iteration lives under `outputs/<run-name>/`.
- Documentation: iteration log, fraud definition notes, and the Track II submission narrative.
- Documentation site: a static site in `docs_site/` with charts and a visual walkthrough.

## Requirements

Install dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Quick Start (Model 1 Baseline)

```bash
python src/main.py --generate-synthetic --output-dir outputs --run-name model_1
```

## Recommended Runs

Recall-optimized with precision floor:

```bash
python src/main.py --generate-synthetic --output-dir outputs --run-name model_2 --optimize-metric recall --min-precision 0.30
```

Stronger signal + richer features:

```bash
python src/main.py --generate-synthetic --output-dir outputs --run-name model_3 --optimize-metric recall --min-precision 0.30
```

Best ROC-AUC focus:

```bash
python src/main.py --generate-synthetic --output-dir outputs --run-name model_4 --optimize-metric recall --min-precision 0.30
```

## Key Parameters

- `--rows`: number of synthetic rows (default 50000).
- `--contamination`: Isolation Forest contamination rate (default 0.05).
- `--anomaly-threshold`: suspicious flag cutoff for fraud_score (default 0.70).
- `--optimize-metric`: threshold tuning objective (`f1` or `recall`).
- `--min-precision`: precision floor during threshold search (e.g., 0.30).
- `--run-name`: folder name for a versioned run under `outputs/`.

## Expected Input Schema

Required columns:
- transaction_id
- user_id
- program_type
- region
- amount
- date
- device_id
- history_score
- time_between_claims
- reported_anomalies

Optional column:
- fraud_label (0/1)

## Outputs Per Run

Stored under `outputs/<run-name>/`:
- `synthetic_data.csv` (if generated)
- `data_snapshot.csv`
- `transaction_level.csv`
- `cluster_summary.csv`
- `region_summary.csv`
- `audit_recommendations.csv`
- `metrics.json`
- `run_summary.json`
- `models/*`
- `plots/*` (ROC, PR, confusion matrix, feature importance, etc.)
- `tables/*` (metrics_table, classification_report, curve data)
- `run.log`

## Documentation

- `docs/INSIGHTS.md` for detailed iteration analysis.
- `docs/ITERATIONS.md` for model-by-model changes and run commands.
- `docs/FRAUD_DEFINITION.md` for operational definitions and alignment notes.
- `docs/submission_track2.md` for the Track II narrative.
- `docs_site/` for the static documentation site with charts.

## How It Works (Short Version)

1) Preprocess and encode features.
2) Isolation Forest generates a fraud_score and suspicious flag.
3) If labels exist, a supervised model outputs fraud_probability.
4) Thresholds are tuned to maximize recall under a precision floor.
5) Clustering and graph analysis surface systemic risk patterns.
6) Artifacts and plots are saved for auditability.

## Notes

- Unsupervised scores are always produced; supervised outputs require labels.
- ROC-AUC is prioritized for model selection because it measures ranking quality.
- All runs are reproducible: same config -> same artifacts.
