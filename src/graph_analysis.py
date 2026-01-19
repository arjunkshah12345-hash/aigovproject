import itertools

import networkx as nx


def build_user_graph(df):
    graph = nx.Graph()
    user_scores = df.groupby("user_id")["fraud_score"].mean().to_dict()

    for user_id, score in user_scores.items():
        graph.add_node(user_id, fraud_score=score)

    for device_id, group in df.groupby("device_id"):
        users = group["user_id"].unique().tolist()
        if len(users) >= 2:
            for u1, u2 in itertools.combinations(users, 2):
                graph.add_edge(u1, u2, reason="shared_device")

    return graph


def summarize_components(graph):
    components = []
    for idx, nodes in enumerate(nx.connected_components(graph)):
        scores = [graph.nodes[n].get("fraud_score", 0.0) for n in nodes]
        components.append(
            {
                "component_id": idx,
                "num_users": len(nodes),
                "avg_user_fraud_score": sum(scores) / max(len(scores), 1),
            }
        )
    components = sorted(components, key=lambda x: x["avg_user_fraud_score"], reverse=True)
    return components
