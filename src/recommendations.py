import pandas as pd


def build_recommendations(df, cluster_metrics, component_metrics, top_n=20, risk_threshold=0.7):
    recommendations = []

    user_scores = (
        df.groupby("user_id")["fraud_score"]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
    )
    for user_id, score in user_scores.items():
        recommendations.append(
            {
                "action_type": "user_review",
                "target": user_id,
                "risk_score": float(score),
                "confidence_score": float(score),
                "risk_threshold": float(risk_threshold),
                "reason": "High average fraud score",
            }
        )

    for cluster in cluster_metrics[:10]:
        recommendations.append(
            {
                "action_type": "cluster_audit",
                "target": f"cluster_{cluster['cluster_id']}",
                "risk_score": float(cluster["avg_fraud_score"]),
                "confidence_score": float(cluster["avg_fraud_score"]),
                "risk_threshold": float(risk_threshold),
                "reason": f"Suspicious cluster with {cluster['num_suspicious']} transactions",
            }
        )

    for component in component_metrics[:10]:
        recommendations.append(
            {
                "action_type": "network_review",
                "target": f"component_{component['component_id']}",
                "risk_score": float(component["avg_user_fraud_score"]),
                "confidence_score": float(component["avg_user_fraud_score"]),
                "risk_threshold": float(risk_threshold),
                "reason": f"Shared device network with {component['num_users']} users",
            }
        )

    region_scores = (
        df.groupby("region")["fraud_score"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )
    for region, score in region_scores.items():
        recommendations.append(
            {
                "action_type": "region_focus",
                "target": region,
                "risk_score": float(score),
                "confidence_score": float(score),
                "risk_threshold": float(risk_threshold),
                "reason": "High regional fraud concentration",
            }
        )

    return pd.DataFrame(recommendations)
