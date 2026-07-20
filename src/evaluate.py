from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import bootstrap_logloss_ci, probability_metrics


def slice_masks(validation: pd.DataFrame, training: pd.DataFrame) -> dict[str, np.ndarray]:
    seen_character = validation["character_id"].isin(training["character_id"])
    seen_device = validation["device_id"].isin(training["device_id"])
    seen_ip = validation["device_ip"].isin(training["device_ip"])
    age_days = (validation["hour_dt"] - validation["created_at"]).dt.total_seconds() / 86400
    char_counts = training["character_id"].value_counts()
    high_volume = validation["character_id"].map(char_counts).fillna(0) >= char_counts.quantile(.75)
    masks = {
        "all": np.ones(len(validation), dtype=bool), "seen_character": seen_character, "unseen_character": ~seen_character,
        "seen_device_id": seen_device, "unseen_device_id": ~seen_device, "seen_device_ip": seen_ip,
        "unseen_device_ip": ~seen_ip, "character_age_0_1_day": age_days <= 1,
        "early_turn_1_3": validation["conversation_turn"] <= 3, "late_turn_11_plus": validation["conversation_turn"] >= 11,
        "high_volume_character": high_volume, "low_volume_character": ~high_volume,
    }
    for value in sorted(validation["safety_tier"].unique()):
        masks[f"safety_{value}"] = validation["safety_tier"] == value
    for value in sorted(validation["creator_type"].unique()):
        masks[f"creator_{value}"] = validation["creator_type"] == value
    for value in sorted(validation["hour_dt"].dt.date.unique()):
        masks[f"date_{value}"] = validation["hour_dt"].dt.date == value
    return masks


def evaluate_slices(validation, training, prediction_columns: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for slice_name, mask in slice_masks(validation, training).items():
        mask = np.asarray(mask)
        for model, predictions in prediction_columns.items():
            row = probability_metrics(validation.loc[mask, "click"], predictions[mask], model, slice_name)
            # Bootstrap all small/decision-relevant slices; cap at 50k for tractability.
            y = validation.loc[mask, "click"].to_numpy()
            p = predictions[mask]
            if len(y) > 50_000:
                rng = np.random.default_rng(42)
                idx = rng.choice(len(y), 50_000, replace=False)
                y, p = y[idx], p[idx]
            row["log_loss_ci_low"], row["log_loss_ci_high"] = bootstrap_logloss_ci(y, p, iterations=100)
            rows.append(row)
    return pd.DataFrame(rows)
