# Iteration Insights

This file logs observations and decisions for each model iteration. Add new sections for each run.

## Model 1 (Baseline)

Run folder: `final/outputs/model_1/`

Artifacts present:
- Data: `synthetic_data.csv`, `data_snapshot.csv`, `transaction_level.csv`
- Metrics: `metrics.json`, `tables/metrics_table.csv`, `tables/classification_report.csv`
- Charts: `plots/fraud_score_histogram.png`, `plots/model_metrics.png`, `plots/roc_curve.png`,
  `plots/pr_curve.png`, `plots/confusion_matrix.png`, `plots/feature_importance.png`,
  `plots/cluster_region_heatmap.png`
- Models: `models/preprocessor.joblib`, `models/anomaly_model.joblib`,
  `models/supervised_model.joblib`
- Logs: `run.log`

Key metrics (supervised):
- Default threshold: accuracy 0.6598, precision 0.3616, recall 0.5025, F1 0.4206, ROC-AUC 0.6328
- Tuned (F1) threshold 0.47: accuracy 0.6440, precision 0.3558, recall 0.5534, F1 0.4331
- Recall threshold 0.10: accuracy 0.2458, precision 0.2458, recall 1.0000, F1 0.3945

Interpretation:
- The model separates classes moderately (ROC-AUC ~0.63); there is room to improve ranking.
- Optimizing for F1 increases recall with a small precision drop vs. default.
- The recall-optimized threshold catches all positives but creates many false positives.

Primary gaps identified for Model 2:
- Increase separability (raise ROC-AUC) with stronger features and a more expressive model.
- Improve recall while keeping precision above a practical floor (reduce investigation overload).
- Calibrate thresholds to align with capacity rather than default probability 0.5.

Next-step focus (Model 2):
- Optimize for recall under a precision constraint (e.g., recall-max with precision >= 0.30).
- Add features that capture user/device linkage and program-level behavior.
- Compare alternate classifiers (e.g., Extra Trees / gradient boosting) and select by ROC-AUC.

## Model 2 (Recall-optimized with precision constraint)

Run command (recommended):

```bash
python src/main.py --generate-synthetic --output-dir outputs --run-name model_2 --optimize-metric recall --min-precision 0.30
```

Changes:
- Added model selection between Random Forest and Extra Trees using ROC-AUC.
- Added a precision constraint during threshold tuning to keep false positives manageable.
- Threshold selection now maximizes recall subject to the precision floor.

Expected outcome:
- Higher recall than Model 1, while maintaining precision at or above the chosen floor.

Metrics to record after running Model 2:
- Model selection: `outputs/model_2/metrics.json -> model_selection`
- Default threshold: `outputs/model_2/metrics.json -> default_threshold`
- Tuned threshold: `outputs/model_2/metrics.json -> tuned_threshold`
- Recall threshold: `outputs/model_2/metrics.json -> recall_threshold`
- Precision floor: `outputs/model_2/metrics.json -> min_precision_constraint`

Actual results (Model 2 run with min_precision=0.30):
- Model selection: chosen_model random_forest (ROC-AUC: RF 0.6329, ET 0.6201)
- Default threshold: accuracy 0.6595, precision 0.3620, recall 0.5056, F1 0.4219
- Recall-optimized threshold 0.45: accuracy 0.5753, precision 0.3194, recall 0.6439, F1 0.4270
- Precision floor: 0.30

Insight:
- The precision floor constraint increased recall from ~0.51 to ~0.64 with a moderate precision drop.
- ROC-AUC remains flat vs. Model 1, suggesting feature signal limits in the synthetic data.
  Next improvement should focus on stronger signal engineering or a more separable generator.

## Model 3 (Stronger fraud signal + richer behavioral features)

Run command (recommended):

```bash
python src/main.py --generate-synthetic --output-dir outputs --run-name model_3 --optimize-metric recall --min-precision 0.30
```

Changes:
- Synthetic generator now injects coordinated fraud rings (shared devices, burst dates).
- Added behavioral features: user program diversity, device user count, user amount z-score,
  and rolling 7-day / 30-day claim counts.
- Increased default dataset size to 30,000 for stability.

Rationale:
- Fraud rings and temporal bursts create stronger separation for recall.
- Behavioral deviations (rolling counts, z-scores) improve signal without leakage.

Actual results (Model 3 run with min_precision=0.30):
- Model selection: chosen_model random_forest (ROC-AUC: RF 0.7615, ET 0.7487)
- Default threshold: accuracy 0.7575, precision 0.6324, recall 0.4935, F1 0.5544
- Recall-optimized threshold 0.05: accuracy 0.3057, precision 0.3057, recall 1.0000, F1 0.4682
- Precision floor: 0.30

Insight:
- ROC-AUC jumped from ~0.63 to ~0.76, indicating stronger separation.
- Default threshold precision improved significantly, but recall remains moderate.
- Recall-optimized threshold hits the precision floor and maximizes recall as intended.

## Model 4 (Best ROC-AUC focus)

Run command (recommended):

```bash
python src/main.py --generate-synthetic --output-dir outputs --run-name model_4 --optimize-metric recall --min-precision 0.30
```

Changes:
- Expanded fraud ring injection (higher ring rate + boosted history score).
- Added richer behavior features (region diversity, rolling user amount means).
- Increased default dataset size to 50,000.
- Added model selection candidate: HistGradientBoosting (with class-weighted sampling).

Rationale:
- Gradient boosting typically improves ranking quality (ROC-AUC).
- Richer time-window features improve separation between normal and fraudulent patterns.

Actual results (Model 4 run with min_precision=0.30):
- Model selection: chosen_model random_forest (ROC-AUC: RF 0.7616, ET 0.7599, HGB 0.7603)
- Default threshold: accuracy 0.7590, precision 0.6736, recall 0.4708, F1 0.5542
- Recall-optimized threshold 0.05: accuracy 0.3182, precision 0.3182, recall 1.0000, F1 0.4828
- Precision floor: 0.30

Insight:
- ROC-AUC is essentially unchanged vs. Model 3; the ranking ceiling appears near ~0.76.
- Default precision improved slightly, but recall at default threshold remains moderate.
