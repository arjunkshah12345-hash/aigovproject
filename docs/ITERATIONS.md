# Model Iterations Log

This log captures each iteration, the changes made, and the rationale. Metrics are captured from each run folder under `final/outputs/`.

## Model 1 (Baseline)

Run command:

```bash
python src/main.py --generate-synthetic --output-dir outputs --run-name model_1
```

Artifacts expected in `final/outputs/model_1/`:
- `synthetic_data.csv`
- `data_snapshot.csv`
- `transaction_level.csv`
- `metrics.json`
- `run_summary.json`
- `models/*`
- `plots/*`
- `tables/*`
- `run.log`

Metrics to record:
- Default threshold: `metrics.json -> default_threshold`
- Tuned threshold: `metrics.json -> tuned_threshold`
- Recall threshold: `metrics.json -> recall_threshold`

Notes:
- Add observed metrics here after running Model 1.

## Model 2 (Planned)

Planned changes:
- [Describe synthetic data changes]
- [Describe feature engineering changes]
- [Describe model selection/hyperparameter changes]

Rationale:
- [Why the changes are expected to improve accuracy/recall]

## Model 3 (Planned)

Planned changes:
- [Describe model changes]
- [Describe new validation strategy]
