import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay


sns.set_theme(style="whitegrid")


def plot_fraud_histogram(df, output_dir):
    plt.figure(figsize=(8, 4))
    sns.histplot(df["fraud_score"], bins=30, kde=True)
    plt.title("Fraud Score Distribution")
    plt.xlabel("Fraud Score")
    plt.tight_layout()
    path = os.path.join(output_dir, "plots", "fraud_score_histogram.png")
    plt.savefig(path)
    plt.close()


def plot_cluster_heatmap(df, output_dir):
    if "cluster_id" not in df.columns:
        return
    pivot = (
        df[df["cluster_id"] >= 0]
        .pivot_table(index="region", columns="cluster_id", values="fraud_score", aggfunc="mean")
    )
    if pivot.empty:
        return
    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot, cmap="YlOrRd")
    plt.title("Average Fraud Score by Region and Cluster")
    plt.tight_layout()
    path = os.path.join(output_dir, "plots", "cluster_region_heatmap.png")
    plt.savefig(path)
    plt.close()


def plot_feature_importance(feature_importance, output_dir):
    if not feature_importance:
        return
    data = pd.DataFrame(feature_importance)
    plt.figure(figsize=(8, 5))
    sns.barplot(data=data, x="importance", y="feature", orient="h")
    plt.title("Top Feature Importances")
    plt.tight_layout()
    path = os.path.join(output_dir, "plots", "feature_importance.png")
    plt.savefig(path)
    plt.close()


def plot_metrics(metrics, output_dir):
    if not metrics:
        return
    if "tuned_threshold" in metrics:
        metrics = metrics["tuned_threshold"]
    allowed = {"accuracy", "precision", "recall", "f1_score", "roc_auc"}
    data = pd.DataFrame(
        {
            "metric": [k for k in metrics.keys() if k in allowed],
            "value": [metrics[k] for k in metrics.keys() if k in allowed],
        }
    )
    plt.figure(figsize=(7, 4))
    sns.barplot(data=data, x="metric", y="value")
    plt.title("Supervised Model Metrics")
    plt.ylim(0, 1)
    plt.tight_layout()
    path = os.path.join(output_dir, "plots", "model_metrics.png")
    plt.savefig(path)
    plt.close()


def plot_roc_pr_curves(y_true, y_proba, output_dir):
    plt.figure(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, y_proba)
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "plots", "roc_curve.png"))
    plt.close()

    plt.figure(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_proba)
    plt.title("Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "plots", "pr_curve.png"))
    plt.close()


def plot_confusion_matrix(y_true, y_pred, output_dir):
    plt.figure(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "plots", "confusion_matrix.png"))
    plt.close()
