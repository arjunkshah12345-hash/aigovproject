# Early Fraud Detection in Public Aid (Final)

This folder is a clean, versioned training protocol for fraud detection. Each model run is stored in its own folder with full artifacts: logs, charts, tables, models, data snapshots, and metrics.

## Quick Start (Model 1)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/main.py --generate-synthetic --output-dir outputs --run-name model_1
```

To maximize recall while enforcing a minimum precision, use:

```bash
python src/main.py --generate-synthetic --output-dir outputs --run-name model_2 --optimize-metric recall --min-precision 0.30
```

Model 3 (stronger signal + features):

```bash
python src/main.py --generate-synthetic --output-dir outputs --run-name model_3 --optimize-metric recall --min-precision 0.30
```

Model 4 (best ROC-AUC focus):

```bash
python src/main.py --generate-synthetic --output-dir outputs --run-name model_4 --optimize-metric recall --min-precision 0.30
```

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

## Outputs per Run

Stored under `final/outputs/<run-name>/`:
- `synthetic_data.csv`
- `data_snapshot.csv`
- `transaction_level.csv`
- `cluster_summary.csv`
- `region_summary.csv`
- `audit_recommendations.csv`
- `metrics.json`
- `run_summary.json`
- `models/*`
- `plots/*`
- `tables/*`
- `run.log`

## Documentation

- `docs/ITERATIONS.md` for model-by-model changes and metrics.
- `docs/FRAUD_DEFINITION.md` for operational definitions and industry alignment.

## Notes

- Isolation Forest provides anomaly scores and flags.
- Random Forest provides supervised probabilities when labels exist.
- Thresholds are optimized for F1 or recall.
