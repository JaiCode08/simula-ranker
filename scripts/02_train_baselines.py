from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.config import METRIC_DIR, MODEL_DIR, PREDICTION_DIR, PREPARED_PATH, ensure_artifact_dirs
from src.data import read_prepared, split_masks
from src.metrics import probability_metrics
from src.train_baselines import fit_group_prior, fit_hashed_logistic, predict_hashed, save_baseline_models, select_group_alpha


def main() -> None:
    ensure_artifact_dirs(); frame = read_prepared(PREPARED_PATH)
    fit_mask, calibration_mask, validation_mask = split_masks(frame)
    training = frame[fit_mask | calibration_mask].copy(); validation = frame[validation_mask].copy()
    global_ctr = float(training.click.mean()); global_pred = np.full(len(validation), global_ctr)
    alpha, alpha_scores = select_group_alpha(training)
    group = fit_group_prior(training, alpha); group_pred = group.predict(validation)
    hashed = fit_hashed_logistic(training); hashed_pred = predict_hashed(hashed, validation)
    save_baseline_models(global_ctr, group, hashed, MODEL_DIR)
    rows = [probability_metrics(validation.click, global_pred, "global_prior"), probability_metrics(validation.click, group_pred, "group_prior"), probability_metrics(validation.click, hashed_pred, "hashed_logistic")]
    pd.DataFrame(rows).to_csv(METRIC_DIR / "baseline_metrics.csv", index=False)
    alpha_scores.to_csv(METRIC_DIR / "group_prior_alpha_selection.csv", index=False)
    pd.DataFrame({"impression_row_id": validation.impression_row_id, "id": validation.id, "hour_dt": validation.hour_dt, "click": validation.click, "global_prior": global_pred, "group_prior": group_pred, "hashed_logistic": hashed_pred}).to_parquet(PREDICTION_DIR / "baseline_validation.parquet", index=False)
    print(pd.DataFrame(rows)[["model", "log_loss", "roc_auc", "brier"]].to_string(index=False))


if __name__ == "__main__": main()
