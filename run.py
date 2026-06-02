"""
MLOps Batch Job: Rolling Mean Signal Pipeline
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rolling-mean signal pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV (OHLCV)")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path for log file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_path: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler – full detail
    fh = logging.FileHandler(log_path, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler – INFO and above
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


# ---------------------------------------------------------------------------
# Config loading & validation
# ---------------------------------------------------------------------------

REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file did not parse to a mapping / dictionary.")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    # Type / range checks
    if not isinstance(cfg["seed"], int):
        raise ValueError(f"Config 'seed' must be an integer, got: {type(cfg['seed'])}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise ValueError("Config 'version' must be a non-empty string.")

    logger.info("Config loaded  - seed=%s  window=%s  version=%s",
                cfg["seed"], cfg["window"], cfg["version"])
    return cfg


# ---------------------------------------------------------------------------
# Dataset loading & validation
# ---------------------------------------------------------------------------

def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty (zero rows after header).")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Coerce close to numeric; flag rows that failed
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    bad_rows = df["close"].isna().sum()
    if bad_rows > 0:
        logger.warning("%d row(s) had non-numeric 'close' values - they will be dropped.", bad_rows)
        df = df.dropna(subset=["close"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid rows remain after cleaning 'close' column.")

    logger.info("Dataset loaded - %d rows, %d columns", len(df), len(df.columns))
    logger.debug("Columns: %s", list(df.columns))
    return df


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------

def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    """
    Rolling mean over `window` periods (min_periods=window).
    The first (window-1) rows yield NaN and are excluded from signal computation.
    """
    logger.info("Computing rolling mean  (window=%d)...", window)
    rolling = df["close"].rolling(window=window, min_periods=window).mean()
    valid = rolling.notna().sum()
    logger.info("Rolling mean complete - %d valid values, %d NaN (warm-up rows excluded from signal)",
                valid, window - 1)
    return rolling


def compute_signal(df: pd.DataFrame, rolling_mean: pd.Series,
                   logger: logging.Logger) -> pd.Series:
    """
    signal = 1 if close > rolling_mean, else 0.
    Only computed where rolling_mean is non-NaN.
    """
    logger.info("Generating binary signal ...")
    mask = rolling_mean.notna()
    signal = pd.Series(np.nan, index=df.index)
    signal[mask] = (df.loc[mask, "close"] > rolling_mean[mask]).astype(int)
    ones  = int(signal[mask].sum())
    zeros = int((signal[mask] == 0).sum())
    logger.info("Signal generation complete - 1s: %d  0s: %d  (NaN warm-up rows: %d)",
                ones, zeros, int(mask.shape[0] - mask.sum()))
    return signal


# ---------------------------------------------------------------------------
# Metrics writing
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, payload: dict, logger: logging.Logger) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Metrics written to %s", output_path)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    logger = setup_logging(args.log_file)

    logger.info("=" * 60)
    logger.info("MLOps Signal Pipeline - job started")
    logger.info("  input    : %s", args.input)
    logger.info("  config   : %s", args.config)
    logger.info("  output   : %s", args.output)
    logger.info("  log-file : %s", args.log_file)
    logger.info("=" * 60)

    t_start = time.time()
    version = "unknown"

    try:
        # ── 1. Config ────────────────────────────────────────────────────────
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        seed    = cfg["seed"]
        window  = cfg["window"]

        np.random.seed(seed)
        logger.debug("NumPy random seed set to %d", seed)

        # ── 2. Dataset ───────────────────────────────────────────────────────
        df = load_dataset(args.input, logger)

        # ── 3. Rolling mean ──────────────────────────────────────────────────
        rolling_mean = compute_rolling_mean(df, window, logger)

        # ── 4. Signal ────────────────────────────────────────────────────────
        signal = compute_signal(df, rolling_mean, logger)

        # ── 5. Metrics ───────────────────────────────────────────────────────
        valid_mask   = signal.notna()
        #rows_processed = int(valid_mask.sum())
        rows_processed = len(df)
        signal_rate    = float(signal[valid_mask].mean())
        latency_ms     = int((time.time() - t_start) * 1000)

        logger.info("-" * 40)
        logger.info("rows_processed : %d", rows_processed)
        logger.info("signal_rate    : %.6f", signal_rate)
        logger.info("latency_ms     : %d", latency_ms)
        logger.info("-" * 40)

        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          round(signal_rate, 4),
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success",
        }

    except Exception as exc:
        latency_ms = int((time.time() - t_start) * 1000)
        logger.exception("Pipeline failed: %s", exc)
        metrics = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc),
            "latency_ms":    latency_ms,
        }
        write_metrics(args.output, metrics, logger)
        logger.info("Job ended with status=error")
        sys.exit(1)

    write_metrics(args.output, metrics, logger)
    print(json.dumps(metrics, indent=2))      # stdout as required
    logger.info("Job ended with status=success")


if __name__ == "__main__":
    main()
