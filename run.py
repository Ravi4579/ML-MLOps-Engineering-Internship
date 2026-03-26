import argparse
import logging
import json
import yaml
import pandas as pd
import numpy as np
import time
import sys
import os


def setup_logging(log_file):
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )


def load_config(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError("Config file not found")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    required = ["seed", "window", "version"]

    for key in required:
        if key not in config:
            raise ValueError(f"Missing config field: {key}")

    return config


def load_dataset(input_path):
    if not os.path.exists(input_path):
        raise FileNotFoundError("Input file not found")

    df = pd.read_csv(input_path)

    if df.empty:
        raise ValueError("CSV file is empty")

    if "close" not in df.columns:
        raise ValueError("Missing required column: close")

    return df


def compute_signal(df, window):
    df["rolling_mean"] = df["close"].rolling(window=window).mean()

    df["signal"] = np.where(
        df["close"] > df["rolling_mean"],
        1,
        0
    )

    df = df.dropna()

    return df


def write_metrics(output_path, metrics):
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-file", required=True)

    args = parser.parse_args()

    setup_logging(args.log_file)

    start_time = time.time()

    try:
        logging.info("Job started")

        config = load_config(args.config)

        seed = config["seed"]
        window = config["window"]
        version = config["version"]

        logging.info(
            f"Config loaded: seed={seed}, window={window}, version={version}"
        )

        np.random.seed(seed)

        df = load_dataset(args.input)

        logging.info(f"Rows loaded: {len(df)}")

        df = compute_signal(df, window)

        rows_processed = len(df)

        signal_rate = df["signal"].mean()

        latency_ms = int(
            (time.time() - start_time) * 1000
        )

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(float(signal_rate), 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success"
        }

        logging.info(f"Metrics: {metrics}")
        logging.info("Job finished successfully")

        write_metrics(args.output, metrics)

        print(json.dumps(metrics))

        sys.exit(0)

    except Exception as e:

        logging.exception("Job failed")

        metrics = {
            "version": "v1",
            "status": "error",
            "error_message": str(e)
        }

        write_metrics(args.output, metrics)

        print(json.dumps(metrics))

        sys.exit(1)


if __name__ == "__main__":
    main()
