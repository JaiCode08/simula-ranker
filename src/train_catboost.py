from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .metrics import probability_metrics

VARIANTS = ["core", "character_id", "structured", "text", "conversation", "full", "no_device_ip", "no_device_id", "diagnostic"]
VARIANT_LABELS = {
    "core": "Core ad-tech fields", "character_id": "Core + character ID",
    "structured": "Core + structured character metadata", "text": "Core + character text",
    "conversation": "Core + conversation features", "full": "Production-safe full",
    "no_device_ip": "Full without device IP", "no_device_id": "Full without device ID",
    "diagnostic": "Full with diagnostic fields",
}


def train_model(x_train, y_train, categorical, x_eval, y_eval, params: dict, verbose=False):
    model = CatBoostClassifier(
        loss_function="Logloss", eval_metric="Logloss", random_seed=42,
        allow_writing_files=False, thread_count=-1, verbose=100 if verbose else False, **params,
    )
    started = time.perf_counter()
    model.fit(x_train, y_train, cat_features=categorical, eval_set=(x_eval, y_eval), early_stopping_rounds=50)
    return model, time.perf_counter() - started


def controlled_comparison(builder, fit: pd.DataFrame, calibration: pd.DataFrame) -> pd.DataFrame:
    # Tuning is deliberately budgeted: use the most recent chronological rows,
    # preserving order and avoiding a costly full-grid search.
    tune_fit = fit.tail(min(len(fit), 250_000))
    tune_calibration = calibration.head(min(len(calibration), 60_000))
    x_fit, cats = builder.transform(tune_fit, "full")
    x_cal, _ = builder.transform(tune_calibration, "full")
    configs = [
        {"name": "shallow_fast", "depth": 6, "learning_rate": 0.10, "l2_leaf_reg": 5, "iterations": 100},
        {"name": "balanced", "depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 5, "iterations": 140},
        {"name": "regularized", "depth": 8, "learning_rate": 0.03, "l2_leaf_reg": 10, "iterations": 180},
    ]
    rows = []
    for config in configs:
        name = config.pop("name")
        model, seconds = train_model(x_fit, tune_fit["click"], cats, x_cal, tune_calibration["click"], config)
        row = probability_metrics(tune_calibration["click"], model.predict_proba(x_cal)[:, 1], name)
        row.update({"depth": config["depth"], "learning_rate": config["learning_rate"], "l2_leaf_reg": config["l2_leaf_reg"], "best_iteration": model.get_best_iteration(), "train_seconds": seconds})
        row.update({"tuning_train_rows": len(tune_fit), "tuning_validation_rows": len(tune_calibration)})
        rows.append(row)
    return pd.DataFrame(rows)


def train_variant(builder, fit, calibration, validation, variant, params, model_path: Path | None = None):
    x_fit, cats = builder.transform(fit, variant)
    x_cal, _ = builder.transform(calibration, variant)
    x_val, _ = builder.transform(validation, variant)
    model, seconds = train_model(x_fit, fit["click"], cats, x_cal, calibration["click"], params)
    val_pred = model.predict_proba(x_val)[:, 1]
    if model_path is not None:
        model.save_model(model_path)
    metrics = probability_metrics(validation["click"], val_pred, VARIANT_LABELS[variant])
    metrics.update({"variant": variant, "best_iteration": model.get_best_iteration(), "train_seconds": seconds, "feature_count": x_fit.shape[1]})
    return model, val_pred, metrics
