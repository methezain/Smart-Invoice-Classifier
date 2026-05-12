"""
Invoice Categorizer — Prediction & API Inference
==================================================
Load a trained model and classify documents.
Supports both local JSON files and production API fetch.
"""

import json
import numpy as np
import pandas as pd

from pipeline import add_derived_features, get_logger, load_artifacts, load_config

log = get_logger()

# ─────────────────────────────────────────────────────────────────────────────
# Inference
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
    """Predict labels for records. Keeps existing labels, ML-predicts the rest."""
    pipe, le = load_artifacts()
    cfg = load_config()

    needs_ml = []
    for i, rec in enumerate(records):
        label = rec.get("label")
        if isinstance(label, str) and label.strip():
            rec["label_source"] = rec.get("label_source", "existing")
        else:
            needs_ml.append(i)

    if needs_ml:
        ml_records = [records[i] for i in needs_ml]
        df = pd.DataFrame(ml_records)
        if "label" not in df.columns:
            df["label"] = "Unknown"

        df = _ensure_columns(df, cfg)
        df = add_derived_features(df)
        X = df.drop(columns=["label"], errors="ignore")
        labels = le.inverse_transform(pipe.predict(X))

        for idx, label in zip(needs_ml, labels):
            records[idx]["label"] = label
            records[idx]["label_source"] = "ml_model"

    existing = len(records) - len(needs_ml)
    log.info("Predicted %d records — existing: %d, ML: %d", len(records), existing, len(needs_ml))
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
