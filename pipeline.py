"""
Invoice Categorizer — Data + Training Pipeline
================================================
Load → Label → Clean → Split → Train → Evaluate → Save

One file. Read top-to-bottom to understand the entire pipeline.
"""

import json
import logging
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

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
        fh = logging.FileHandler("logs/pipeline.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


log = get_logger()

# ─────────────────────────────────────────────────────────────────────────────
# Label Map — (type, subType) → category
# ─────────────────────────────────────────────────────────────────────────────

LABEL_MAP = {
    ("Type11", 1):            "Inventory_Purchase",
    ("Type16", 0):            "Inventory_Purchase",
    ("Type10", 0):            "Inventory_Purchase",
    ("Receipt", 0):           "Payment",
    ("Receipt", 1):           "Payment",
    ("Type10", 1):            "Operating_Cost",
    ("Type9", 0):             "Operating_Cost",
    ("Type13", 0):            "Operating_Cost",
    ("Type12", 0):            "Operating_Cost",
    ("Type14", 0):            "Operating_Cost",
    ("Type16", 1):            "Operating_Cost",
    ("Type14", 1):            "Operating_Cost",
    ("Type15", 0):            "Operating_Cost",
    ("Type29", 0):            "Operating_Cost",
    ("Type21", 2):            "Sales",
    ("Type21", 0):            "Sales",
    ("Invoice", 0):           "Sales",
    ("ProForma", 0):          "Sales",
    ("Type62", 0):            "Sales",
    ("WarehouseRelease", 0):  "Stock_Movement",
    ("WarehouseReceipt", 0):  "Stock_Movement",
    ("Type11", 0):            "Sales_Return",
    ("Type36", 0):            "Sales_Return",
    ("Type67", 0):            "Sales_Return",
}

# ─────────────────────────────────────────────────────────────────────────────
# Data Loading & Labelling
# ─────────────────────────────────────────────────────────────────────────────


def load_and_label(raw_path):
    """Load JSON records and apply rule-based labels."""
    with open(raw_path, encoding="utf-8") as f:
        records = json.load(f)
    log.info("Loaded %d records from %s", len(records), raw_path)

    for rec in records:
        key = (rec["type"], rec["subType"])
        rec["label"] = LABEL_MAP.get(key, "Unknown")

    unknown = [(r["type"], r["subType"]) for r in records if r["label"] == "Unknown"]
    log.info("Labelled %d records | unknown: %d", len(records), len(unknown))
    for combo, cnt in Counter(unknown).most_common():
        log.warning("  Unknown combo %s — %d records", combo, cnt)

    return records

# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────


def to_dataframe(records):
    """Convert records to DataFrame with only configured columns."""
    cfg = load_config()
    keep = cfg["features"]["numerical"] + cfg["features"]["categorical"] + ["label"]
    df = pd.DataFrame(records)
    keep = [c for c in keep if c in df.columns]
    return df[keep]


def clean(df):
    """Drop Unknown labels, fill missing values."""
    cfg = load_config()
    num_cols = [c for c in cfg["features"]["numerical"] if c in df.columns]
    cat_cols = [c for c in cfg["features"]["categorical"] if c in df.columns]

    before = len(df)
    df = df[df["label"] != "Unknown"].copy()
    log.info("Dropped %d Unknown rows (%d → %d)", before - len(df), before, len(df))

    df[num_cols] = df[num_cols].fillna(0)
    df[cat_cols] = df[cat_cols].fillna("missing").astype(str)
    return df


def split(df):
    """Stratified train/val/test split."""
    cfg = load_config()
    test_size = cfg["data"]["test_size"]
    val_size = cfg["data"]["val_size"]
    seed = cfg["data"]["random_state"]

    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed,
    )
    relative_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=relative_val, stratify=train_val["label"], random_state=seed,
    )

    log.info("Split — train: %d  val: %d  test: %d", len(train), len(val), len(test))
    return train, val, test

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


def build_preprocessor(df):
    """Build sklearn ColumnTransformer for the feature set."""
    cfg = load_config()
    num_cols = [c for c in cfg["features"]["numerical"] if c in df.columns]
    cat_cols = [c for c in cfg["features"]["categorical"] if c in df.columns]
    derived = [c for c in cfg["features"].get("derived", []) if c in df.columns]
    num_cols = num_cols + derived

    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ], remainder="drop")

# ─────────────────────────────────────────────────────────────────────────────
# Model Registry — add new models here
# ─────────────────────────────────────────────────────────────────────────────

MODELS = {
    "random_forest":      RandomForestClassifier,
}


def get_model(cfg):
    """Instantiate classifier from config. To add a new model:
    1. Add its class to MODELS dict above (or an if-branch for lazy imports)
    2. Add hyperparameters under training.hyperparameters in config.yaml
    """
    model_type = cfg["training"]["model_type"]
    params = cfg["training"]["hyperparameters"].get(model_type, {})

    # Lazy import for optional dependencies
    if model_type == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**params)

    if model_type not in MODELS:
        available = list(MODELS.keys()) + ["xgboost"]
        raise ValueError(f"Unknown model: {model_type}. Available: {available}")

    return MODELS[model_type](**params)

# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────


def train(train_df, val_df=None):
    """Train sklearn Pipeline (preprocessor + classifier). Returns (pipeline, label_encoder)."""
    cfg = load_config()

    train_df = add_derived_features(train_df)
    X_train = train_df.drop(columns=["label"])
    y_raw = train_df["label"] 

    le = LabelEncoder()
    y_train = le.fit_transform(y_raw)

    pipe = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", get_model(cfg)),
    ])

    log.info("Training %s on %d samples...", cfg["training"]["model_type"], len(X_train))
    pipe.fit(X_train, y_train)
    log.info("Train accuracy: %.4f", pipe.score(X_train, y_train))

    # Feature importance check
    clf = pipe.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        pre = pipe.named_steps["preprocessor"]
        names = pre.get_feature_names_out()
        importances = clf.feature_importances_
        log.info("Top 15 feature importances:")
        for name, imp in sorted(zip(names, importances), key=lambda x: -x[1])[:15]:
            log.info("  %.4f  %s", imp, name)

    if val_df is not None:
        val_df = add_derived_features(val_df)
        X_val = val_df.drop(columns=["label"])
        y_val = le.transform(val_df["label"])
        log.info("Val accuracy: %.4f", pipe.score(X_val, y_val))

    return pipe, le

# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────


def evaluate(pipe, le, test_df):
    """Evaluate on test set. Returns metrics dict."""
    test_df = add_derived_features(test_df)
    X_test = test_df.drop(columns=["label"])
    y_true = le.transform(test_df["label"])
    y_pred = pipe.predict(X_test)

    names = list(le.classes_)
    labels = list(range(len(names)))

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=names, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_names": names,
    }

    log.info("Test accuracy: %.4f | F1 macro: %.4f", metrics["accuracy"], metrics["f1_macro"])
    log.info("\n%s", metrics["classification_report"])
    return metrics

# ─────────────────────────────────────────────────────────────────────────────
# Save / Load Artifacts
# ─────────────────────────────────────────────────────────────────────────────


def save_artifacts(pipe, le, metrics):
    """Save model, label encoder, and metrics to disk."""
    cfg = load_config()
    out = Path(cfg["model"]["artifacts_dir"])
    out.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipe, out / cfg["model"]["model_filename"])
    joblib.dump(le, out / cfg["model"]["label_encoder_filename"])

    with open(out / cfg["model"]["metrics_filename"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    log.info("Artifacts saved → %s/", out)


def load_artifacts():
    """Load trained pipeline and label encoder from disk."""
    cfg = load_config()
    model_dir = Path(cfg["model"]["artifacts_dir"])
    pipe = joblib.load(model_dir / cfg["model"]["model_filename"])
    le = joblib.load(model_dir / cfg["model"]["label_encoder_filename"])
    log.info("Model loaded from %s/", model_dir)
    return pipe, le

# ─────────────────────────────────────────────────────────────────────────────
# Full Pipelines
# ─────────────────────────────────────────────────────────────────────────────


def run_data_pipeline(raw_path=None):
    """Ingest → Label → Clean → Split → Save CSVs."""
    cfg = load_config()
    raw_path = raw_path or cfg["data"]["raw_path"]

    log.info("=== DATA PIPELINE START ===")

    records = load_and_label(raw_path)

    # Save labelled JSON
    labelled_path = Path(cfg["data"]["labelled_path"])
    labelled_path.parent.mkdir(parents=True, exist_ok=True)
    with open(labelled_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    df = to_dataframe(records)
    df = clean(df)
    train_df, val_df, test_df = split(df)

    for split_df, key in [(train_df, "train_path"), (val_df, "val_path"), (test_df, "test_path")]:
        path = Path(cfg["data"][key])
        path.parent.mkdir(parents=True, exist_ok=True)
        split_df.to_csv(path, index=False)

    log.info("=== DATA PIPELINE COMPLETE ===")
    return train_df, val_df, test_df


def run_training_pipeline():
    """Load splits → Train → Evaluate → Save."""
    cfg = load_config()

    log.info("=== TRAINING PIPELINE START ===")

    # Try loading CSVs first, fall back to labelled JSON
    paths = [Path(cfg["data"][k]) for k in ("train_path", "val_path", "test_path")]
    if all(p.exists() for p in paths):
        train_df, val_df, test_df = [pd.read_csv(p) for p in paths]
        log.info("Loaded splits — train: %d  val: %d  test: %d",
                 len(train_df), len(val_df), len(test_df))
    else:
        candidates = [Path(cfg["data"]["labelled_path"]), Path("labelled_data.json")]
        labelled = next((p for p in candidates if p.exists()), None)
        if labelled is None:
            raise FileNotFoundError(
                "No training data found. Run data pipeline first or provide labelled_data.json"
            )
        df = clean(to_dataframe(pd.read_json(labelled).to_dict(orient="records")))
        train_df, val_df, test_df = split(df)

    pipe, le = train(train_df, val_df)
    metrics = evaluate(pipe, le, test_df)
    save_artifacts(pipe, le, metrics)

    log.info("=== TRAINING PIPELINE COMPLETE ===")


if __name__ == "__main__":
    run_data_pipeline("data\\raw\\subeikt_docs.json")
    run_training_pipeline()
