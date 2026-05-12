"""
Invoice Categorizer — Lightweight Inference Module
====================================================
Standalone module for deployment. No training dependencies.
Requires only: joblib, pandas, numpy, pyyaml, scikit-learn (runtime).
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

# ─────────────────────────────────────────────────────────────────────────────
# Config & Logging
# ─────────────────────────────────────────────────────────────────────────────

_config_cache = None


def load_config(path=None):
    """Load YAML config (cached after first call)."""
    global _config_cache
    if _config_cache is not None and path is None:
        return _config_cache
    cfg_path = Path(path) if path else Path(__file__).parent / "config.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path is None:
        _config_cache = cfg
    return cfg


def get_logger(name="invoice_categorizer"):
    """Simple dual-output logger (console + file)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        logger.addHandler(console)
        Path("logs").mkdir(exist_ok=True)
        fh = logging.FileHandler("logs/inference.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


log = get_logger()

# ─────────────────────────────────────────────────────────────────────────────
# Load Model Artifacts
# ─────────────────────────────────────────────────────────────────────────────


def load_artifacts():
    """Load trained pipeline and label encoder from disk."""
    cfg = load_config()
    model_dir = Path(cfg["model"]["artifacts_dir"])
    pipe = joblib.load(model_dir / cfg["model"]["model_filename"])
    le = joblib.load(model_dir / cfg["model"]["label_encoder_filename"])
    log.info("Model loaded from %s/", model_dir)
    return pipe, le

# ─────────────────────────────────────────────────────────────────────────────
# Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────


def add_derived_features(df):
    """Create engineered features from raw fields."""
    df = df.copy()

    df["has_related_document"] = (
        (df["relatedDocumentId"] != 0).astype(int)
        if "relatedDocumentId" in df.columns else 0
    )
    df["has_original_number"] = (
        (df["originalNumber"].str.len() > 0).astype(int)
        if "originalNumber" in df.columns else 0
    )
    df["has_remarks"] = (
        (df["remarks"].str.len() > 0).astype(int)
        if "remarks" in df.columns else 0
    )

    if {"totalAmount", "paidCashAmount", "paidTransferAmount", "paidCardAmount"}.issubset(df.columns):
        df["paid_ratio"] = np.where(
            df["totalAmount"] != 0,
            (df["paidCashAmount"] + df["paidTransferAmount"] + df["paidCardAmount"]) / df["totalAmount"],
            0,
        )
    else:
        df["paid_ratio"] = 0

    df["is_foreign_currency"] = (
        (df["currency"] != "PLN").astype(int)
        if "currency" in df.columns else 0
    )
    return df

# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing & Prediction
# ─────────────────────────────────────────────────────────────────────────────


def _ensure_columns(df, cfg):
    """Make sure all expected feature columns exist for inference payloads."""
    df = df.copy()

    for col in cfg["features"]["numerical"]:
        if col not in df.columns:
            df[col] = 0
    for col in cfg["features"]["categorical"]:
        if col not in df.columns:
            df[col] = "missing"

    num_cols = [c for c in cfg["features"]["numerical"] if c in df.columns]
    cat_cols = [c for c in cfg["features"]["categorical"] if c in df.columns]

    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], 0)
    df[cat_cols] = df[cat_cols].fillna("missing").astype(str)
    return df


def predict(records):
    """Predict labels for all records via ML model."""
    pipe, le = load_artifacts()
    cfg = load_config()

    df = pd.DataFrame(records)
    df = _ensure_columns(df, cfg)
    df = add_derived_features(df)
    X = df.drop(columns=["label"], errors="ignore")
    labels = le.inverse_transform(pipe.predict(X))

    for rec, label in zip(records, labels):
        rec["label"] = label
        rec["label_source"] = "ml_model"

    log.info("Predicted %d records", len(records))
    return records


if __name__ == "__main__":
    input_path = "raw_subeikt_docs.json"
    output_path = "subeikt_docs_labelled.json"

    with open(input_path, encoding="utf-8") as f:
        records = json.load(f)

    records = predict(records)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    log.info("Saved → %s", output_path)
