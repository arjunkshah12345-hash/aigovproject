# Fraud Definition and Industry Alignment (Draft)

This document defines fraud indicators for public aid transactions and outlines where industry references are needed. It does **not** include external statistics yet because no sources were provided. Provide citations and I will replace placeholders with verified numbers.

## Operational Fraud Definition (Modeling)

A transaction is considered fraudulent if it meets one or more of the following operational criteria:

- Identity misuse: multiple users sharing the same device or repeated claims from the same device with inconsistent identifiers.
- Frequency abuse: abnormally short intervals between claims relative to typical user behavior.
- Amount outliers: unusually high amounts compared to program norms or the user's history.
- Recurrent anomalies: a pattern of prior anomalies associated with the user or device.
- Geographic inconsistency: high-risk regions or sudden region changes without program justification.

These criteria are used to generate the synthetic label and to guide model features.

## Industry Alignment (Needs Sources)

Please provide sources (audits, government reports, academic papers, or program integrity guidance) for the following:

- Typical fraud incidence rates by program type (SNAP, Housing, Unemployment, Medicaid).
- Common fraud typologies (identity misuse, synthetic identities, collusion, duplicate claims).
- Known thresholds or risk signals used by program integrity teams.
- Typical investigation capacity constraints and acceptable false positive rates.

Once sources are provided, this document will include:
- A baseline fraud prevalence range (with citations).
- A prioritization strategy aligned with investigation capacity.
- Calibrated thresholds that reflect real-world tradeoffs.

## Why This Matters for Model Design

- Prevalence drives threshold selection and cost-sensitive decisions.
- Fraud typologies inform feature engineering and graph linkage.
- Program constraints shape recall vs. precision optimization.

## Placeholder for Sources (Add Here)

- [Source A: title, date, URL]
- [Source B: title, date, URL]
