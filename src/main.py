import argparse
import logging
import os

import pandas as pd

from data_generation import generate_synthetic_data
from pipeline import FraudDetectionPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Early Fraud Detection Pipeline")
    parser.add_argument("--input-csv", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--run-name", type=str, default="model_1")
    parser.add_argument("--generate-synthetic", action="store_true")
    parser.add_argument("--rows", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--contamination", type=float, default=0.05)
    parser.add_argument("--anomaly-threshold", type=float, default=0.7)
    parser.add_argument("--n-clusters", type=int, default=5)
    parser.add_argument(
        "--optimize-metric",
        type=str,
        default="f1",
        choices=["f1", "recall"],
    )
    parser.add_argument("--min-precision", type=float, default=None)
    return parser.parse_args()


def load_data(args):
    if args.input_csv:
        if not os.path.exists(args.input_csv):
            raise FileNotFoundError(f"Input CSV not found: {args.input_csv}")
        df = pd.read_csv(args.input_csv)
        return df

    if args.generate_synthetic:
        return generate_synthetic_data(n_rows=args.rows, seed=args.seed, include_labels=True)

    raise ValueError("Provide --input-csv or --generate-synthetic")


def configure_logging(output_dir):
    log_path = os.path.join(output_dir, "run.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        ],
    )


def main():
    args = parse_args()
    output_dir = os.path.join(args.output_dir, args.run_name)
    os.makedirs(output_dir, exist_ok=True)

    configure_logging(output_dir)

    df = load_data(args)
    df.to_csv(os.path.join(output_dir, "synthetic_data.csv"), index=False)

    config = {
        "contamination": args.contamination,
        "anomaly_threshold": args.anomaly_threshold,
        "n_clusters": args.n_clusters,
        "optimize_metric": args.optimize_metric,
        "min_precision": args.min_precision,
    }

    pipeline = FraudDetectionPipeline(config=config)
    results = pipeline.run(df, output_dir)
    logging.info("Pipeline completed")
    logging.info("Metrics: %s", results.get("metrics"))


if __name__ == "__main__":
    main()
