import logging

import numpy as np


def get_feature_names(preprocessor, categorical_cols, numeric_cols):
    cat_features = []
    if hasattr(preprocessor, "named_transformers_"):
        encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
        cat_features = encoder.get_feature_names_out(categorical_cols).tolist()
    return cat_features + numeric_cols


def compute_feature_importance(model, features, feature_names):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        importances = np.zeros(len(feature_names))

    sorted_idx = np.argsort(importances)[::-1]
    top = [
        {"feature": feature_names[i], "importance": float(importances[i])}
        for i in sorted_idx[:20]
    ]
    return top


def compute_shap_values(model, features, feature_names, max_rows=200):
    try:
        import shap

        sample = features[:max_rows]
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_abs = np.abs(shap_values).mean(axis=0)
        sorted_idx = np.argsort(mean_abs)[::-1]
        top = [
            {"feature": feature_names[i], "mean_abs_shap": float(mean_abs[i])}
            for i in sorted_idx[:20]
        ]
        return top
    except Exception:
        logging.warning("SHAP not available, falling back to model importances")
        return None
