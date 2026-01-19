import numpy as np
from sklearn.cluster import KMeans


def cluster_suspicious(features, suspicious_mask, n_clusters=5, random_state=42):
    suspicious_idx = np.where(suspicious_mask == 1)[0]
    if suspicious_idx.size == 0:
        return {}, np.full(features.shape[0], -1)

    subset = features[suspicious_idx]
    k = min(n_clusters, subset.shape[0])
    model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    cluster_labels = model.fit_predict(subset)

    full_labels = np.full(features.shape[0], -1)
    full_labels[suspicious_idx] = cluster_labels

    return model, full_labels


def cluster_metrics(df, fraud_scores, cluster_labels):
    metrics = []
    for cluster_id in sorted(set(cluster_labels)):
        if cluster_id == -1:
            continue
        cluster_df = df.loc[cluster_labels == cluster_id]
        avg_score = fraud_scores[cluster_labels == cluster_id].mean()
        region_counts = cluster_df["region"].value_counts(dropna=False)
        top_region = region_counts.index[0]
        top_region_share = region_counts.iloc[0] / max(region_counts.sum(), 1)
        cluster_users = cluster_df["user_id"].unique().tolist()
        total_transactions = df[df["user_id"].isin(cluster_users)].shape[0]
        fraud_density = cluster_df.shape[0] / max(total_transactions, 1)
        metrics.append(
            {
                "cluster_id": int(cluster_id),
                "num_suspicious": int(cluster_df.shape[0]),
                "avg_fraud_score": float(avg_score),
                "fraud_density": float(fraud_density),
                "top_region": str(top_region),
                "top_region_share": float(top_region_share),
            }
        )

    metrics = sorted(metrics, key=lambda x: x["avg_fraud_score"], reverse=True)
    for rank, item in enumerate(metrics, start=1):
        item["risk_rank"] = rank
    return metrics
