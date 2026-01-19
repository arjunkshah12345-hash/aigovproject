import json

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def evaluate_metrics(y_true, y_pred, y_proba):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def find_best_threshold(y_true, y_proba, metric="f1", min_precision=None):
    thresholds = np.linspace(0.05, 0.95, 181)
    best_threshold = 0.5
    best_value = -1.0
    for thresh in thresholds:
        preds = (y_proba >= thresh).astype(int)
        precision = precision_score(y_true, preds, zero_division=0)
        if min_precision is not None and precision < min_precision:
            continue
        if metric == "recall":
            value = recall_score(y_true, preds, zero_division=0)
        else:
            value = f1_score(y_true, preds, zero_division=0)
        if value > best_value:
            best_value = value
            best_threshold = float(thresh)
    if best_value < 0:
        return 0.5, 0.0
    return best_threshold, float(best_value)


def train_supervised(
    features,
    labels,
    random_state=42,
    optimize_metric="f1",
    min_precision=None,
):
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=random_state,
        stratify=labels,
    )

    candidates = {
        "random_forest": RandomForestClassifier(
            n_estimators=600,
            max_depth=16,
            min_samples_leaf=2,
            random_state=random_state,
            class_weight="balanced_subsample",
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=600,
            max_depth=18,
            min_samples_leaf=2,
            random_state=random_state,
            class_weight="balanced",
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.08,
            max_iter=300,
            random_state=random_state,
        ),
    }

    candidate_scores = {}
    candidate_proba = {}
    class_weights = {
        0: len(y_train) / max((y_train == 0).sum(), 1),
        1: len(y_train) / max((y_train == 1).sum(), 1),
    }
    sample_weight = np.array([class_weights[label] for label in y_train])

    for name, model in candidates.items():
        if name == "hist_gradient_boosting":
            X_train_dense = X_train
            X_test_dense = X_test
            if sparse.issparse(X_train):
                X_train_dense = X_train.toarray()
                X_test_dense = X_test.toarray()
            model.fit(X_train_dense, y_train, sample_weight=sample_weight)
            proba = model.predict_proba(X_test_dense)[:, 1]
            candidate_scores[name] = roc_auc_score(y_test, proba)
            candidate_proba[name] = (model, proba)
        else:
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_test)[:, 1]
            candidate_scores[name] = roc_auc_score(y_test, proba)
            candidate_proba[name] = (model, proba)

    best_name = max(candidate_scores, key=candidate_scores.get)
    model, proba = candidate_proba[best_name]
    default_preds = (proba >= 0.5).astype(int)
    default_metrics = evaluate_metrics(y_test, default_preds, proba)

    best_threshold, best_value = find_best_threshold(
        y_test, proba, metric=optimize_metric, min_precision=min_precision
    )
    tuned_preds = (proba >= best_threshold).astype(int)
    tuned_metrics = evaluate_metrics(y_test, tuned_preds, proba)
    tuned_metrics["best_threshold"] = float(best_threshold)
    tuned_metrics["optimized_for"] = optimize_metric
    tuned_metrics["optimized_metric_value"] = float(best_value)

    recall_threshold, recall_value = find_best_threshold(
        y_test, proba, metric="recall", min_precision=min_precision
    )
    recall_preds = (proba >= recall_threshold).astype(int)
    recall_metrics = evaluate_metrics(y_test, recall_preds, proba)
    recall_metrics["best_threshold"] = float(recall_threshold)
    recall_metrics["optimized_for"] = "recall"
    recall_metrics["optimized_metric_value"] = float(recall_value)

    metrics = {
        "model_selection": {
            "chosen_model": best_name,
            "candidate_roc_auc": candidate_scores,
        },
        "default_threshold": default_metrics,
        "tuned_threshold": tuned_metrics,
        "recall_threshold": recall_metrics,
        "min_precision_constraint": min_precision,
    }

    report = classification_report(y_test, tuned_preds, output_dict=True, zero_division=0)

    eval_data = {
        "y_test": y_test,
        "proba": proba,
        "default_preds": default_preds,
        "tuned_preds": tuned_preds,
        "recall_preds": recall_preds,
    }

    return model, metrics, best_threshold, eval_data, report


def serialize_metrics(metrics, path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
