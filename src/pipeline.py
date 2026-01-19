import json
import logging
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import precision_recall_curve, roc_curve

from anomaly_detection import fit_isolation_forest, flag_suspicious, score_anomalies
from clustering import cluster_metrics, cluster_suspicious
from explainability import (
    compute_feature_importance,
    compute_shap_values,
    get_feature_names,
)
from graph_analysis import build_user_graph, summarize_components
from preprocessing import preprocess_dataframe
from recommendations import build_recommendations
from supervised import serialize_metrics, train_supervised
from visualization import (
    plot_cluster_heatmap,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_fraud_histogram,
    plot_metrics,
    plot_roc_pr_curves,
)


class FraudDetectionPipeline:
    def __init__(self, config=None):
        self.config = config or {}
        self.preprocessor = None
        self.anomaly_model = None
        self.supervised_model = None

    def run(self, df, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "models"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "tables"), exist_ok=True)

        logging.info("Preprocessing data")
        df, features, preprocessor, categorical_cols, numeric_cols = preprocess_dataframe(df)
        self.preprocessor = preprocessor

        logging.info("Training anomaly detection model")
        contamination = self.config.get("contamination", 0.05)
        threshold = self.config.get("anomaly_threshold", 0.7)
        self.anomaly_model = fit_isolation_forest(features, contamination=contamination)
        df["fraud_score"] = score_anomalies(self.anomaly_model, features)
        df["suspicious_flag"] = flag_suspicious(df["fraud_score"].values, threshold=threshold)

        metrics = {}
        eval_data = None
        report = None
        features_for_supervised = features
        if sparse.issparse(features):
            features_for_supervised = sparse.hstack(
                [features, df["fraud_score"].values.reshape(-1, 1)], format="csr"
            )
        else:
            features_for_supervised = np.column_stack([features, df["fraud_score"].values])

        if "fraud_label" in df.columns and df["fraud_label"].nunique() > 1:
            logging.info("Training supervised classifier")
            optimize_metric = self.config.get("optimize_metric", "f1")
            (
                self.supervised_model,
                metrics,
                best_threshold,
                eval_data,
                report,
            ) = train_supervised(
                features_for_supervised,
                df["fraud_label"].values,
                optimize_metric=optimize_metric,
                min_precision=self.config.get("min_precision"),
            )
            df["fraud_probability"] = self.supervised_model.predict_proba(
                features_for_supervised
            )[:, 1]
            df["predicted_label"] = (
                df["fraud_probability"] >= best_threshold
            ).astype(int)
        else:
            df["fraud_probability"] = None
            df["predicted_label"] = None

        metrics_path = os.path.join(output_dir, "metrics.json")
        serialize_metrics(metrics, metrics_path)
        if metrics:
            metrics_rows = []
            for key, values in metrics.items():
                if isinstance(values, dict):
                    row = {"variant": key}
                    row.update(values)
                    metrics_rows.append(row)
            if metrics_rows:
                pd.DataFrame(metrics_rows).to_csv(
                    os.path.join(output_dir, "tables", "metrics_table.csv"), index=False
                )

        logging.info("Clustering suspicious transactions")
        cluster_model, cluster_labels = cluster_suspicious(
            features,
            df["suspicious_flag"].values,
            n_clusters=self.config.get("n_clusters", 5),
        )
        df["cluster_id"] = cluster_labels
        cluster_summary = cluster_metrics(df, df["fraud_score"].values, cluster_labels)

        logging.info("Building user graph")
        graph = build_user_graph(df)
        component_summary = summarize_components(graph)

        logging.info("Generating recommendations")
        recommendations = build_recommendations(
            df, cluster_summary, component_summary, risk_threshold=threshold
        )

        logging.info("Building explainability")
        feature_names = get_feature_names(preprocessor, categorical_cols, numeric_cols)
        feature_names.append("fraud_score")
        feature_importance = None
        shap_summary = None
        if self.supervised_model:
            shap_summary = compute_shap_values(
                self.supervised_model, features_for_supervised, feature_names
            )
            feature_importance = compute_feature_importance(
                self.supervised_model, features_for_supervised, feature_names
            )

        logging.info("Saving outputs")
        df.to_csv(os.path.join(output_dir, "transaction_level.csv"), index=False)
        df.to_csv(os.path.join(output_dir, "data_snapshot.csv"), index=False)
        pd.DataFrame(cluster_summary).to_csv(
            os.path.join(output_dir, "cluster_summary.csv"), index=False
        )
        region_summary = (
            df.groupby("region")["fraud_score"]
            .mean()
            .reset_index()
            .sort_values(by="fraud_score", ascending=False)
        )
        region_summary.to_csv(
            os.path.join(output_dir, "region_summary.csv"), index=False
        )
        recommendations.to_csv(
            os.path.join(output_dir, "audit_recommendations.csv"), index=False
        )

        joblib.dump(
            self.preprocessor, os.path.join(output_dir, "models", "preprocessor.joblib")
        )
        joblib.dump(
            self.anomaly_model, os.path.join(output_dir, "models", "anomaly_model.joblib")
        )
        if self.supervised_model:
            joblib.dump(
                self.supervised_model,
                os.path.join(output_dir, "models", "supervised_model.joblib"),
            )

        if feature_importance:
            with open(
                os.path.join(output_dir, "feature_importance.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(feature_importance, handle, indent=2)
            pd.DataFrame(feature_importance).to_csv(
                os.path.join(output_dir, "tables", "feature_importance.csv"), index=False
            )

        if shap_summary:
            with open(
                os.path.join(output_dir, "shap_summary.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(shap_summary, handle, indent=2)

        if report:
            pd.DataFrame(report).transpose().to_csv(
                os.path.join(output_dir, "tables", "classification_report.csv")
            )

        plot_fraud_histogram(df, output_dir)
        plot_cluster_heatmap(df, output_dir)
        plot_feature_importance(feature_importance, output_dir)
        plot_metrics(metrics, output_dir)
        if eval_data:
            plot_roc_pr_curves(eval_data["y_test"], eval_data["proba"], output_dir)
            plot_confusion_matrix(
                eval_data["y_test"], eval_data["tuned_preds"], output_dir
            )
            fpr, tpr, roc_thresholds = roc_curve(eval_data["y_test"], eval_data["proba"])
            precision, recall, pr_thresholds = precision_recall_curve(
                eval_data["y_test"], eval_data["proba"]
            )
            pd.DataFrame(
                {"fpr": fpr, "tpr": tpr, "threshold": roc_thresholds}
            ).to_csv(os.path.join(output_dir, "tables", "roc_curve.csv"), index=False)
            pd.DataFrame(
                {
                    "precision": precision,
                    "recall": recall,
                    "threshold": np.append(pr_thresholds, np.nan),
                }
            ).to_csv(os.path.join(output_dir, "tables", "pr_curve.csv"), index=False)
            cm_data = pd.crosstab(
                eval_data["y_test"],
                eval_data["tuned_preds"],
                rownames=["actual"],
                colnames=["predicted"],
            )
            cm_data.to_csv(os.path.join(output_dir, "tables", "confusion_matrix.csv"))

        run_summary = {
            "run_id": datetime.utcnow().strftime("%Y%m%d_%H%M%S"),
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
            "config": self.config,
            "metrics": metrics,
            "num_rows": int(df.shape[0]),
        }
        with open(
            os.path.join(output_dir, "run_summary.json"), "w", encoding="utf-8"
        ) as handle:
            json.dump(run_summary, handle, indent=2)

        return {
            "metrics": metrics,
            "cluster_summary": cluster_summary,
            "component_summary": component_summary,
        }
