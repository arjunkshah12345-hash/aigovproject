import numpy as np
from sklearn.ensemble import IsolationForest


def fit_isolation_forest(features, contamination=0.05, random_state=42):
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=300,
    )
    model.fit(features)
    return model


def score_anomalies(model, features):
    raw_scores = model.decision_function(features)
    scores = -raw_scores
    min_score = scores.min()
    max_score = scores.max()
    normalized = (scores - min_score) / (max_score - min_score + 1e-9)
    return normalized


def flag_suspicious(scores, threshold=0.7):
    return (scores >= threshold).astype(int)
