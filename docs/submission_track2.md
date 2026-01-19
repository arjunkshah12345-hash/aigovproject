# Track II Submission Draft (PDF Content) - Writeup (Video Script is at Line 124)

## Project Title
Early Fraud Detection in Public Aid

## Team Narrative (500+ words)

Community Problem and Beneficiaries
I built this project because the scale of fraud and improper payments in the United States is enormous and persistent. The Government Accountability Office (GAO) estimates total federal fraud losses at $233 billion to $521 billion per year (FY 2018–2022), and the federal government has issued an estimated $2.8 trillion in improper payments since 2003. In 2024 alone, CMS reported more than $140 billion in improper payments across Medicare and Medicaid, and federal student aid programs have had to prevent over $1 billion in fraud in a single year. These numbers show that fraud and payment leakage are not isolated—they are systemic. When fraud happens, legitimate recipients face delays, program capacity shrinks, and public trust erodes. My project, Early Fraud Detection in Public Aid, focuses on identifying risk early so audits can prioritize the most suspicious transactions. The direct beneficiaries are program administrators, taxpayers, and, most importantly, eligible recipients whose benefits are protected when fraud is detected quickly.

AI Methods, Tools, and Platforms
I built the system in Python using open‑source tools for transparency and auditability. The core AI methods are Isolation Forest (unsupervised anomaly detection), Random Forest/Extra Trees/HistGradientBoosting (supervised classification candidates), KMeans for clustering suspicious transactions, and graph analysis of shared devices using NetworkX. I used pandas and NumPy for data processing, scikit‑learn for modeling, Matplotlib/Seaborn for visualization, and SHAP for explainability when available. The system runs locally and can scale to larger datasets.

How AI Helps Solve the Problem
Public aid programs cannot investigate every transaction. The AI component ranks transactions by risk so investigators can focus on the highest‑impact cases. It reduces manual triage time, highlights network patterns (shared devices or clusters), and provides quantitative scores that make audit prioritization consistent and explainable.

How I Quantify Fraud
I quantify fraud as a combination of unusually risky behaviors in a transaction. In synthetic data, I label fraud using signals such as unusually large amounts, very short time between claims, repeated anomalies, and coordinated device‑sharing patterns. In real data, the model does not “declare” fraud by itself; it produces a fraud probability and a suspicious flag so human reviewers can validate. This design keeps the model’s role clear and auditable.

Inputs and Feature Parameters (What the Model Sees)
The base inputs are: `transaction_id`, `user_id`, `program_type`, `region`, `amount`, `date`, `device_id`, `history_score`, `time_between_claims`, and `reported_anomalies`. I encode `program_type`, `region`, and `device_id` with one‑hot encoding and standardize numeric fields. I then compute behavioral features that capture risk patterns:
- Velocity and timing: `claim_velocity`, `claim_month`, `claim_dayofweek`, `is_weekend`.
- Frequency and repetition: `user_claim_count`, `device_claim_count`, `region_claim_count`, `user_claim_frequency`.
- Diversity and linkage: `user_program_diversity`, `user_region_diversity`, `device_user_count`.
- Amount behavior: `amount_per_history`, `user_amount_mean`, `user_amount_std`, `amount_zscore_user`.
- Rolling windows: `user_claims_7d`, `user_claims_30d`, `user_amount_7d_mean`, `user_amount_30d_mean`.

Outputs and Metrics (What We Measure and Why)
The system outputs a fraud score (unsupervised anomaly score), a suspicious flag, and a fraud probability (supervised) when labels exist. I evaluate with accuracy, precision, recall, F1, and ROC‑AUC. ROC‑AUC is prioritized because it measures ranking quality across all thresholds, which matters when agencies must choose different cutoffs depending on staffing and budget. Precision and recall depend on a specific threshold; ROC‑AUC tells me whether the model consistently ranks true fraud higher than normal transactions before any cutoff is chosen.

Metric Meaning (Plain but Technical)
Accuracy measures overall correctness, but it can look good even if a model misses many fraud cases because fraud is rare. Precision is the share of flagged cases that are actually fraud (high precision means fewer false alarms). Recall is the share of true fraud cases that are caught (high recall means fewer misses). F1 balances precision and recall to avoid optimizing only one. ROC‑AUC evaluates how well the model orders fraud above non‑fraud across all possible thresholds; it is the best indicator of ranking quality before a policy cutoff is chosen.

Outputs Saved Each Run
Every run produces a complete, inspectable trail: `transaction_level.csv` with fraud scores and flags, `cluster_summary.csv` for suspicious clusters, `region_summary.csv` for regional concentration, `audit_recommendations.csv` for ranked actions, `metrics.json` and `tables/metrics_table.csv` for performance reporting, plus plots (ROC, PR, confusion matrix, feature importance, fraud‑score histogram). Models and preprocessors are saved as versioned artifacts, and each run writes a timestamped `run_summary.json` and `run.log`.

General Technical Choices
I combine unsupervised anomaly detection (Isolation Forest) with supervised classification when labels exist. This covers both unknown patterns (anomalies) and known fraud signatures. For systemic risk, I cluster suspicious transactions (KMeans) and build a shared‑device graph to identify connected groups. I also enforce a precision floor during threshold tuning to maintain operational feasibility. Every run saves a full artifact set (plots, tables, logs, models, data snapshots) so each iteration is reproducible and auditable.

System Diagram (In Words)
Input transactions → schema validation → imputation → one‑hot encoding + standardization → behavioral feature engineering → Isolation Forest fraud score → suspicious flag → supervised classifier (if labels exist) → probability + thresholded fraud label → clustering + graph analysis → audit recommendations + visualizations → saved artifacts (models, tables, plots, logs).

Parameter Summary (Key Knobs I Tuned)
- Isolation Forest: `n_estimators=300`, `contamination=0.05`, random seed fixed for reproducibility.
- Anomaly threshold: `fraud_score >= 0.70` to flag suspicious transactions.
- Supervised models (selected by ROC‑AUC on held‑out split):
  - Random Forest: `n_estimators=600`, `max_depth=16`, `min_samples_leaf=2`, `class_weight=balanced_subsample`.
  - Extra Trees: `n_estimators=600`, `max_depth=18`, `min_samples_leaf=2`, `class_weight=balanced`.
  - HistGradientBoosting: `max_depth=6`, `learning_rate=0.08`, `max_iter=300`, class‑weighted sample weights.
- Threshold tuning: grid from 0.05 to 0.95 in 0.005 steps; maximize recall subject to `precision >= 0.30`.

Iteration Journey

V1 — Baseline Model
I started with a minimal but complete pipeline: Isolation Forest for anomaly scoring and a Random Forest classifier for supervised prediction. The synthetic data generator used basic signals (large amounts, short time between claims, prior anomalies). This baseline produced ROC‑AUC 0.6328 and default‑threshold recall 0.5025, indicating only moderate separation between fraud and non‑fraud. Strengths: the pipeline was stable, fully logged, and reproducible. Weakness: the fraud signal in the data was not strong enough to enable high recall without large precision loss.

V2 — Precision‑Constrained Recall
In V2, I focused on threshold strategy rather than model class. I added precision‑constrained threshold tuning: I scan thresholds from 0.05 to 0.95 and maximize recall while requiring precision ≥ 0.30. This increased recall to 0.6439 with precision 0.3194 while ROC‑AUC remained 0.6329. The gain here was operational: better detection under real investigation constraints, without changing the model’s ranking power.

V3 — Stronger Generator + Richer Features
In V3, I improved the data itself. I injected coordinated fraud rings by forcing a subset of transactions to share devices, cluster in time (burst dates), and concentrate in risky programs/regions. I also added richer behavioral features: rolling 7‑ and 30‑day claim counts and rolling amount averages, user program diversity, device user count, and user amount z‑scores. This produced the largest jump in ROC‑AUC—from 0.6329 to 0.7615—meaning the model was now reliably ranking fraudulent transactions above normal ones. At the default threshold, precision reached 0.6324 with recall 0.4935, showing the improved separation.

V4 — Best ROC‑AUC Focus
In V4, I attempted to push ROC‑AUC further by expanding feature windows and adding a new model class. I introduced HistGradientBoosting as a candidate and expanded rolling amount features. The model selection step chose the best classifier by ROC‑AUC on the hold‑out test set. ROC‑AUC plateaued at 0.7616, confirming the ranking ceiling. At the default threshold, precision increased to 0.6736 with recall 0.4708. I also fixed a critical implementation issue: HistGradientBoosting requires dense input while one‑hot encoding yields sparse matrices, so I added conditional dense conversion only for that model to keep memory usage controlled.

Overall Model Comparison (Summary)
V1 established a working pipeline. V2 improved recall using precision‑constrained thresholding. V3 delivered the largest leap in ranking quality (ROC‑AUC ~0.76) by improving data realism and feature richness. V4 matched the best ROC‑AUC, confirming the model class was no longer the limiting factor. This progression demonstrates a disciplined, data‑driven iteration process.

What Went Well
The most successful technical decision was focusing on data realism and behavioral feature engineering. The jump in ROC‑AUC after adding fraud‑ring behavior and rolling activity features confirmed that the model learned meaningful risk patterns. The iteration protocol—saving full artifacts for every run—made comparisons precise and reproducible, which is critical for credibility in public‑sector AI.

Areas for Improvement
The ROC‑AUC plateau around ~0.76 suggests that further gains require even richer signals (e.g., verified income, household composition, merchant/provider identifiers, cross‑program linkage) that are not in the current schema. In a real deployment, I would add calibrated probability outputs, cross‑validation for stability, and a cost‑sensitive threshold strategy aligned to investigation capacity. I would also add bias and fairness checks by region and program type to ensure the model’s false‑positive rates are not unevenly distributed.

Challenges and How I Addressed Them (Iteration Log)
I ran multiple iterations and logged every run under `final/outputs/` with full metrics, plots, and models. Model 1 was the baseline (Isolation Forest + Random Forest) with limited separability (ROC‑AUC ~0.63). Model 2 introduced precision‑constrained thresholding, which raised recall while keeping precision above 0.30. Model 3 improved data realism by injecting coordinated fraud rings (shared devices, burst claim dates, risky program types) and added behavioral features (rolling counts and z‑scores), which raised ROC‑AUC to ~0.76. Model 4 added HistGradientBoosting and expanded feature windows; ROC‑AUC remained ~0.76, indicating the ranking ceiling was data‑driven rather than model‑class‑driven. I also fixed a critical implementation issue: HistGradientBoosting requires dense inputs while one‑hot encoding produces sparse matrices, so I added a conditional conversion to dense arrays for that model only to avoid runtime errors and ensure a fair model selection comparison.

Creativity and Innovation
This project is innovative in its layered design and auditability. I combine anomaly detection, supervised classification, clustering of suspicious transactions, and network analysis of shared devices. This yields transaction‑level and systemic insights (e.g., suspicious clusters and device‑linked networks). I also created a full iteration protocol that saves every artifact per run (models, charts, metrics tables, and logs). This makes improvements traceable and scientifically reproducible.

Testing, Verification, and Accuracy
I tested the system using accuracy, precision, recall, F1 score, and ROC‑AUC, and I generated ROC curves, precision‑recall curves, and confusion matrices. I log metrics for default, tuned, and recall‑optimized thresholds in every run. All outputs are stored in `final/outputs/` and summarized in `final/docs/INSIGHTS.md`, including model selection scores and threshold values.

Learning and Responsible Use
This work deepened my understanding of how model performance depends on data quality and why transparency matters. I learned that “best performance” is not a single metric: it must align with investigation capacity and fairness. I also learned to state boundaries clearly. Some fraud types (like misreported income or household size) require data that is not in the schema, so my system does not claim to detect them without additional verification.

What I Learned
I learned how to build modular AI systems, evaluate them using real‑world constraints, and document improvement cycles. I also learned how to connect AI outputs to policy needs by making thresholds adjustable and storing evidence for each iteration. This process taught me to use AI responsibly and with accountability.

Glossary (Short, Non‑Technical)
- Claim: one public aid transaction (e.g., SNAP payment, housing assistance payout).
- Fraud score: anomaly score from Isolation Forest; higher means more unusual.
- Fraud probability: supervised model’s likelihood estimate when labels exist.
- Threshold: the cutoff that turns a probability into a yes/no flag.
- Precision floor: minimum acceptable precision used during threshold tuning.

Additional Notes
This submission includes a complete pipeline and a model‑training protocol that can scale to larger datasets. I will include a short demo video (≤4 minutes) showing the system workflow and outputs.

## AI Tools and Sources Cited
- GAO estimate of federal fraud losses (FY 2018–2022): [Add GAO report link]
- Improper payments total since 2003 (federal): [Add source link]
- CMS improper payments in 2024: [Add CMS report link]
- Federal student aid fraud prevention ($1B+): [Add source link]
- Python 3.12.6
- pandas: https://pandas.pydata.org/
- NumPy: https://numpy.org/
- scikit‑learn: https://scikit-learn.org/
- SHAP: https://shap.readthedocs.io/
- NetworkX: https://networkx.org/
- Matplotlib: https://matplotlib.org/
- Seaborn: https://seaborn.pydata.org/

## Video Link (Placeholder)
- [Add your video link here]

## Certification of Originality (Placeholder)
- The project submission is original content created by the team specifically for the Challenge.
- All AI tools or technologies used are identified and credited.
- All research and artifacts (maps, photos, etc.) are identified and credited.

-------------------------------------

Video Script: 

Hi, my name is Arjun Shah, and I built an AI system called “Early Fraud Detection in Public Aid.”

  Public aid programs are essential—but fraud and improper payments are a persistent problem. When fraud happens, it doesn’t just cost money; it delays legitimate claims, drains program capacity, and reduces
  trust in public systems. My goal was to build a system that detects fraud earlier, ranks risky transactions, and provides transparent outputs so auditors can act quickly and responsibly.

  This is not just a model—it’s a full pipeline. It’s designed to run on real datasets or on a synthetic dataset that matches the public‑aid transaction schema. The dataset schema includes:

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
  - optional fraud_label

  I structured the pipeline around two principles:

  1. Fraud signals are behavioral patterns, not single fields.
  2. All decisions must be auditable, reproducible, and documented.

  How I quantify fraud
  In synthetic data, I define fraud based on a combination of risky signals. These include very high claim amounts, unusually short time between claims, repeated anomalies, and coordinated activity patterns
  like shared devices or bursts of claims in the same region. That “fraud signal” is converted into a probability and sampled into a binary label.

  In real data, the system never blindly declares fraud. It produces a fraud probability and a suspicious flag, so a human auditor can confirm.

  Pipeline Steps (Technical Walkthrough)

  Step 1: Preprocessing
  I validate the schema, coerce dates, and fill missing values—median for numerical fields, most‑frequent for categorical. I one‑hot encode categorical fields (program_type, region, device_id) and
  standardize numeric fields with z‑score scaling.

  Step 2: Feature Engineering
  I generate behavioral features that capture the actual risk patterns:

  Velocity and timing:

  - claim_velocity
  - claim_month
  - claim_dayofweek
  - is_weekend

  Frequency and repetition:

  - user_claim_count
  - device_claim_count
  - region_claim_count
  - user_claim_frequency

  Diversity and linkage:

  - user_program_diversity
  - user_region_diversity
  - device_user_count

  Amount behavior:

  - amount_per_history
  - user_amount_mean
  - user_amount_std
  - amount_zscore_user

  Rolling temporal windows:

  - user_claims_7d
  - user_claims_30d
  - user_amount_7d_mean
  - user_amount_30d_mean

  These features matter because fraud is often a deviation from a person’s normal behavior, not a single isolated transaction.

  Step 3: Unsupervised Anomaly Detection
  I run an Isolation Forest with:

  - n_estimators = 300
  - contamination = 0.05
  - fixed random seed

  This model learns the “shape” of normal transactions. The anomaly score is normalized to a fraud_score between 0 and 1. If fraud_score ≥ 0.70, I flag the transaction as suspicious.

  Step 4: Supervised Classification (if labels exist)
  If fraud labels exist, I append the fraud_score as an extra feature and train a supervised model. I compare three candidates:

  Random Forest:

  - n_estimators=600
  - max_depth=16
  - min_samples_leaf=2
  - class_weight=balanced_subsample

  Extra Trees:

  - n_estimators=600
  - max_depth=18
  - min_samples_leaf=2
  - class_weight=balanced

  HistGradientBoosting:

  - max_depth=6
  - learning_rate=0.08
  - max_iter=300
  - class‑weighted sample weights

  I choose the best model by ROC‑AUC on a held‑out test split.

  Step 5: Threshold Optimization
  I tune thresholds from 0.05 to 0.95 in 0.005 increments. My optimization goal is: maximize recall while enforcing a precision floor (typically ≥ 0.30). That keeps detection high while preventing
  operational overload.

  Step 6: Systemic Risk Analysis
  I cluster suspicious transactions using KMeans and build a shared‑device graph to surface coordinated networks. This reveals systemic fraud rings rather than just isolated events.

  Step 7: Outputs and Artifacts
  Every run saves:

  - transaction_level.csv
  - cluster_summary.csv
  - region_summary.csv
  - audit_recommendations.csv
  - metrics.json
  - tables/metrics_table.csv
  - plots (ROC, PR, confusion matrix, feature importance, fraud score histogram)
  - models and preprocessors
  - run.log and run_summary.json

  This gives a full audit trail for every iteration.

  Metrics Explained
  I track five key metrics:

  - Accuracy: overall correctness (not reliable when fraud is rare).
  - Precision: of the flagged claims, how many are fraud.
  - Recall: of all fraud cases, how many are caught.
  - F1: balance between precision and recall.
  - ROC‑AUC: ranking quality across all thresholds.

  I prioritize ROC‑AUC because it measures whether the model consistently ranks fraud above non‑fraud, independent of the threshold policy.

  Iteration Journey (V1 → V4)

  V1 — Baseline
  Models: Isolation Forest + Random Forest.
  Synthetic data: basic signals only.
  Results: ROC‑AUC 0.6328, default recall 0.5025.
  Analysis: The pipeline worked, but the fraud signal was weak. The model could not reliably separate fraud from normal claims.

  V2 — Precision‑Constrained Thresholding
  Change: threshold tuning with precision floor ≥ 0.30.
  Results: recall increased to 0.6439 with precision 0.3194; ROC‑AUC stayed 0.6329.
  Analysis: I improved operational recall, but the ranking quality didn’t change. The bottleneck was still the data.

  V3 — Stronger Generator + Richer Features
  Change: I injected coordinated fraud rings: shared device IDs, burst dates, and risky program/region concentration.
  I added rolling windows, z‑scores, and diversity features.
  Results: ROC‑AUC jumped to 0.7615. Default precision 0.6324, default recall 0.4935.
  Analysis: The biggest jump came from data realism and feature engineering. This proved that stronger behavior signals improve ranking quality more than switching algorithms.

  V4 — Best ROC‑AUC Focus
  Change: I added HistGradientBoosting and expanded rolling amount features.
  Issue: HistGradientBoosting requires dense input while one‑hot encoding produces sparse matrices.
  Fix: I added conditional conversion to dense arrays only for that model.
  Results: ROC‑AUC plateaued at 0.7616. Default precision 0.6736, recall 0.4708.
  Analysis: ROC‑AUC was flat. That means the ceiling is the data’s separability, not the model class.

  What Went Well
  The most successful decision was improving the synthetic generator and adding behavioral features. That created the largest improvement in ROC‑AUC. The full artifact logging also made every improvement
  measurable and defensible.

  Areas for Improvement
  To exceed ROC‑AUC ~0.76, I would need richer, real‑world signals: verified income, household composition, provider or merchant IDs, and cross‑program linkages. I would also add calibration,
  cross‑validation, and fairness checks across regions and programs to ensure responsible deployment.

  Closing
  That’s my project. I built a transparent, reproducible fraud‑detection pipeline, iterated through multiple versions, and documented every change with full outputs and metrics. It is designed to be
  auditable, explainable, and ready for real‑world adaptation.

  My name is Arjun Shah, and this is Early Fraud Detection in Public Aid.