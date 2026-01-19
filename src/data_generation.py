import numpy as np
import pandas as pd


def generate_synthetic_data(n_rows=50000, seed=42, include_labels=True):
    rng = np.random.default_rng(seed)

    program_types = ["SNAP", "Housing", "Unemployment", "Medicaid", "Childcare"]
    regions = [f"ZIP{z:05d}" for z in rng.choice(1000, size=60, replace=False)]

    user_ids = [f"U{idx:06d}" for idx in rng.integers(1, 4500, size=n_rows)]
    device_ids = [f"D{idx:06d}" for idx in rng.integers(1, 1800, size=n_rows)]

    amounts = rng.gamma(shape=2.0, scale=140.0, size=n_rows)
    history_score = rng.integers(0, 45, size=n_rows)
    time_between = rng.exponential(scale=12.0, size=n_rows)
    reported_anomalies = rng.poisson(lam=0.35, size=n_rows)

    base_date = pd.Timestamp("2022-01-01")
    dates = [base_date + pd.Timedelta(days=int(x)) for x in rng.integers(0, 365, size=n_rows)]

    data = pd.DataFrame(
        {
            "transaction_id": [f"T{idx:08d}" for idx in range(n_rows)],
            "user_id": user_ids,
            "program_type": rng.choice(program_types, size=n_rows),
            "region": rng.choice(regions, size=n_rows),
            "amount": amounts,
            "date": dates,
            "device_id": device_ids,
            "history_score": history_score,
            "time_between_claims": time_between,
            "reported_anomalies": reported_anomalies,
        }
    )

    if include_labels:
        risky_users = set(rng.choice(data["user_id"].unique(), size=220, replace=False))
        risky_devices = set(
            rng.choice(data["device_id"].unique(), size=140, replace=False)
        )
        risky_regions = set(rng.choice(regions, size=6, replace=False))
        risky_programs = {"Unemployment", "Housing"}

        ring_users = rng.choice(list(risky_users), size=120, replace=False).tolist()
        ring_devices = rng.choice(list(risky_devices), size=60, replace=False).tolist()
        ring_regions = rng.choice(list(risky_regions), size=3, replace=False).tolist()

        ring_mask = rng.random(n_rows) < 0.08
        ring_indices = np.where(ring_mask)[0]
        if ring_indices.size > 0:
            data.loc[ring_indices, "user_id"] = rng.choice(ring_users, size=ring_indices.size)
            data.loc[ring_indices, "device_id"] = rng.choice(
                ring_devices, size=ring_indices.size
            )
            data.loc[ring_indices, "region"] = rng.choice(
                ring_regions, size=ring_indices.size
            )
            data.loc[ring_indices, "program_type"] = rng.choice(
                list(risky_programs), size=ring_indices.size
            )
            data.loc[ring_indices, "amount"] *= rng.uniform(1.6, 2.4, size=ring_indices.size)
            data.loc[ring_indices, "time_between_claims"] = rng.uniform(
                0.2, 2.0, size=ring_indices.size
            )
            burst_days = rng.integers(120, 160, size=ring_indices.size)
            data.loc[ring_indices, "date"] = [
                base_date + pd.Timedelta(days=int(x)) for x in burst_days
            ]
            data.loc[ring_indices, "reported_anomalies"] += rng.integers(
                1, 3, size=ring_indices.size
            )
            data.loc[ring_indices, "history_score"] += rng.integers(
                3, 10, size=ring_indices.size
            )

        is_risky_user = data["user_id"].isin(risky_users).astype(int)
        is_risky_device = data["device_id"].isin(risky_devices).astype(int)
        is_risky_region = data["region"].isin(risky_regions).astype(int)
        is_risky_program = data["program_type"].isin(risky_programs).astype(int)

        fraud_signal = (
            (data["amount"] > data["amount"].quantile(0.9)).astype(int)
            + (data["time_between_claims"] < 2.5).astype(int)
            + (data["reported_anomalies"] >= 2).astype(int)
            + is_risky_user
            + is_risky_device
            + is_risky_region
            + is_risky_program
        )
        fraud_prob = 1 / (1 + np.exp(-(fraud_signal - 2.1)))
        data["fraud_label"] = rng.binomial(1, fraud_prob)

    return data
