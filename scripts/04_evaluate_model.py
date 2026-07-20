from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from src.config import FIGURE_DIR, METRIC_DIR, PREDICTION_DIR, PREPARED_PATH, ensure_artifact_dirs
from src.data import read_prepared, split_masks
from src.evaluate import evaluate_slices
from src.metrics import decile_table, probability_metrics
from src.train_catboost import VARIANT_LABELS

COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]


def save_bar(frame, metric, title, path):
    fig, ax = plt.subplots(figsize=(9, 5)); ordered = frame.sort_values(metric)
    ax.barh(ordered.model, ordered[metric], color="#4c72b0"); ax.set(title=title, xlabel=metric.replace("_", " "), ylabel="Model")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main() -> None:
    ensure_artifact_dirs(); frame = read_prepared(PREPARED_PATH); _, _, val_mask = split_masks(frame)
    training, validation = frame[~val_mask], frame[val_mask].copy()
    base = pd.read_parquet(PREDICTION_DIR / "baseline_validation.parquet").set_index("impression_row_id")
    main_pred = pd.read_parquet(PREDICTION_DIR / "validation_predictions.parquet").set_index("impression_row_id")
    keys = validation.impression_row_id.to_numpy()
    assert keys.tolist() == main_pred.index.to_list()
    predictions = {
        "global_prior": base.loc[keys, "global_prior"].to_numpy(),
        "group_prior": base.loc[keys, "group_prior"].to_numpy(),
        "hashed_logistic": base.loc[keys, "hashed_logistic"].to_numpy(),
        "catboost_raw": main_pred.raw_pctr.to_numpy(), "catboost_calibrated": main_pred.calibrated_pctr.to_numpy(),
    }
    metrics = pd.DataFrame([probability_metrics(validation.click, p, name) for name, p in predictions.items()])
    metrics.to_csv(METRIC_DIR / "model_metrics.csv", index=False)
    slices = evaluate_slices(validation, training, predictions)
    slices.to_csv(METRIC_DIR / "slice_metrics.csv", index=False)
    deciles = decile_table(validation.click.to_numpy(), predictions["catboost_calibrated"]); deciles.to_csv(METRIC_DIR / "score_deciles.csv", index=False)

    save_bar(metrics, "log_loss", "Final chronological validation log loss", FIGURE_DIR / "model_comparison_logloss.png")
    save_bar(metrics, "roc_auc", "Final chronological validation ROC-AUC", FIGURE_DIR / "model_comparison_auc.png")
    ablation = pd.read_csv(METRIC_DIR / "ablation_metrics.csv")
    save_bar(ablation.rename(columns={"model": "variant_label"}).assign(model=lambda x: x.variant.map(VARIANT_LABELS)), "log_loss", "CatBoost feature ablation: log loss", FIGURE_DIR / "ablation_logloss.png")
    save_bar(ablation.assign(model=lambda x: x.variant.map(VARIANT_LABELS)), "roc_auc", "CatBoost feature ablation: ROC-AUC", FIGURE_DIR / "ablation_auc.png")

    fig, ax = plt.subplots(figsize=(6, 6)); ax.plot([0, 1], [0, 1], "--", color="gray")
    for (name, p), color in zip(predictions.items(), COLORS * 2):
        if name in {"global_prior", "group_prior"}: continue
        observed, predicted = calibration_curve(validation.click, p, n_bins=15, strategy="quantile")
        ax.plot(predicted, observed, marker="o", label=name, color=color)
    ax.set(title="Calibration on final chronological validation", xlabel="Mean predicted CTR", ylabel="Observed CTR"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "calibration_curve.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(predictions["catboost_calibrated"], bins=50, color="#4c72b0"); axes[0].set(title="Calibrated pCTR distribution", xlabel="pCTR", ylabel="Impressions")
    axes[1].plot(deciles.decile, deciles.lift_vs_global, marker="o"); axes[1].axhline(1, color="gray", linestyle="--"); axes[1].set(title="Lift by predicted-score decile", xlabel="Decile (10 = highest)", ylabel="CTR / overall CTR")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "prediction_histogram.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5)); ax.plot(deciles.decile, deciles.lift_vs_global, marker="o"); ax.axhline(1, color="gray", linestyle="--"); ax.set(title="Lift by calibrated pCTR decile", xlabel="Score decile", ylabel="Lift vs overall CTR")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "lift_by_decile.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5)); ax.plot(deciles.decile, deciles.observed_ctr, marker="o", label="Observed"); ax.plot(deciles.decile, deciles.mean_pctr, marker="o", label="Predicted"); ax.set(title="Observed and predicted CTR by score decile", xlabel="Score decile", ylabel="CTR"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "ctr_by_score_decile.png", dpi=160); plt.close(fig)

    daily = slices[(slices.model == "catboost_calibrated") & slices.slice.str.startswith("date_")]
    fig, ax = plt.subplots(figsize=(8, 4.5)); ax.plot(daily.slice.str.replace("date_", ""), daily.log_loss, marker="o"); ax.set(title="Daily validation log loss (Oct 30 is partial)", xlabel="UTC date", ylabel="Log loss")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "daily_validation_metrics.png", dpi=160); plt.close(fig)
    cold_names = ["seen_character", "unseen_character", "seen_device_id", "unseen_device_id", "seen_device_ip", "unseen_device_ip"]
    cold = slices[(slices.model == "catboost_calibrated") & slices.slice.isin(cold_names)]
    fig, ax = plt.subplots(figsize=(9, 4.5)); ax.bar(cold.slice, cold.log_loss, color="#55a868"); ax.tick_params(axis="x", rotation=30); ax.set(title="Cold-start slice log loss with 95% bootstrap intervals", xlabel="Slice", ylabel="Log loss")
    ax.errorbar(range(len(cold)), cold.log_loss, yerr=[cold.log_loss-cold.log_loss_ci_low, cold.log_loss_ci_high-cold.log_loss], fmt="none", color="black", capsize=3)
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "cold_start_slice_metrics.png", dpi=160); plt.close(fig)

    cal = pd.read_csv(METRIC_DIR / "calibration_metrics.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5)); selection = cal[cal.evaluation_set == "calibration_selection"]; ax.bar(selection.model, selection.log_loss, color=COLORS[:len(selection)]); ax.set(title="Calibration method selection on pre-validation period", xlabel="Method", ylabel="Log loss")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "calibration_before_after.png", dpi=160); plt.close(fig)
    print(metrics[["model", "log_loss", "roc_auc", "pr_auc", "brier", "ece_15"]].to_string(index=False))


if __name__ == "__main__": main()
