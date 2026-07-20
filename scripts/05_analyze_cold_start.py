"""Evaluate cold-start slices and build an interpretable character fallback."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import brier_score_loss, log_loss

from src.cold_start import ColdStartHandler, ColdStartProfiler, ENTITY_COLUMNS, HierarchicalCharacterPrior
from src.config import (
    COLD_START_FIGURE_DIR,
    COLD_START_METRIC_DIR,
    COLD_START_MODEL_DIR,
    COLD_START_PREDICTION_DIR,
    COLD_START_TABLE_DIR,
    FINAL_SPLIT,
    METRIC_DIR,
    MODEL_DIR,
    PREDICTION_DIR,
    PREPARED_PATH,
    ensure_artifact_dirs,
)
from src.metrics import probability_metrics
from src.train_catboost import train_model


def metrics_with_intervals(y, p, model: str, slice_name: str, share: float) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    row = probability_metrics(y, p, model, slice_name)
    row["validation_share"] = share
    if len(y) < 2:
        row.update({"log_loss_ci_low": np.nan, "log_loss_ci_high": np.nan, "brier_ci_low": np.nan, "brier_ci_high": np.nan})
        return row
    rng = np.random.default_rng(42)
    sample_y, sample_p = y, p
    if len(y) > 50_000:
        selected = rng.choice(len(y), 50_000, replace=False)
        sample_y, sample_p = y[selected], p[selected]
    logloss_values, brier_values = [], []
    for _ in range(100):
        indices = rng.integers(0, len(sample_y), len(sample_y))
        boot_y, boot_p = sample_y[indices], np.clip(sample_p[indices], 1e-7, 1 - 1e-7)
        logloss_values.append(log_loss(boot_y, boot_p, labels=[0, 1]))
        brier_values.append(brier_score_loss(boot_y, boot_p))
    row["log_loss_ci_low"], row["log_loss_ci_high"] = np.quantile(logloss_values, [0.025, 0.975])
    row["brier_ci_low"], row["brier_ci_high"] = np.quantile(brier_values, [0.025, 0.975])
    return row


def metadata_text_predictions(fit, calibration, validation, builder) -> np.ndarray:
    model_path = COLD_START_MODEL_DIR / "catboost_metadata_text_no_character_id.cbm"
    prediction_path = COLD_START_PREDICTION_DIR / "metadata_text_validation.parquet"
    if model_path.exists() and prediction_path.exists():
        saved = pd.read_parquet(prediction_path)
        if saved["impression_row_id"].tolist() == validation["impression_row_id"].tolist():
            return saved["pctr_metadata_text_no_id"].to_numpy()

    selection = pd.read_csv(METRIC_DIR / "catboost_model_selection.csv")
    best = selection.loc[selection["log_loss"].idxmin()]
    params = {
        "depth": int(best["depth"]),
        "learning_rate": float(best["learning_rate"]),
        "l2_leaf_reg": float(best["l2_leaf_reg"]),
        "iterations": max(100, min(160, int(best["best_iteration"]) + 1)),
    }
    x_fit, categorical = builder.transform(fit, "metadata_text_no_id")
    x_calibration, _ = builder.transform(calibration, "metadata_text_no_id")
    x_validation, _ = builder.transform(validation, "metadata_text_no_id")
    model, seconds = train_model(
        x_fit, fit["click"], categorical, x_calibration, calibration["click"], params
    )
    model.save_model(model_path)
    predictions = model.predict_proba(x_validation)[:, 1]
    pd.DataFrame({
        "impression_row_id": validation["impression_row_id"].to_numpy(),
        "pctr_metadata_text_no_id": predictions,
    }).to_parquet(prediction_path, index=False)
    pd.DataFrame([{
        **params,
        "best_iteration": model.get_best_iteration(),
        "train_seconds": seconds,
        "fit_rows": len(fit),
        "calibration_rows": len(calibration),
        "validation_rows": len(validation),
        "feature_count": x_fit.shape[1],
    }]).to_csv(COLD_START_METRIC_DIR / "metadata_text_model_fit.csv", index=False)
    return predictions


def main() -> None:
    ensure_artifact_dirs()
    frame = pd.read_parquet(PREPARED_PATH)
    final_boundary = pd.Timestamp(FINAL_SPLIT)
    fit_boundary = pd.Timestamp("2014-10-27 12:00:00+00:00")
    fit = frame[frame["hour_dt"] < fit_boundary].copy()
    calibration = frame[(frame["hour_dt"] >= fit_boundary) & (frame["hour_dt"] < final_boundary)].copy()
    training = frame[frame["hour_dt"] < final_boundary].copy()
    validation = frame[frame["hour_dt"] >= final_boundary].copy()

    stage1 = pd.read_parquet(PREDICTION_DIR / "validation_predictions.parquet")
    if stage1["impression_row_id"].tolist() != validation["impression_row_id"].tolist():
        raise RuntimeError("Stage 1 predictions do not align with final validation rows")
    builder = joblib.load(MODEL_DIR / "feature_builder.pkl")
    metadata_text = metadata_text_predictions(fit, calibration, validation, builder)

    profiler = ColdStartProfiler().fit(training)
    flags = profiler.transform(validation)
    prior = HierarchicalCharacterPrior(alpha=50, min_observations=100).fit(training)
    cohort_pctr, cohort_source = prior.predict(validation)
    global_pctr = np.full(len(validation), prior.global_ctr)
    primary_calibrated = stage1["calibrated_pctr"].to_numpy()

    handler = ColdStartHandler(profiler, prior, graduation_impressions=100)
    routes = handler.route(validation, primary_calibrated, metadata_text)
    route_output = pd.concat([
        validation[["impression_row_id", "character_id", "click"]].reset_index(drop=True),
        flags.reset_index(drop=True),
        routes[["cohort_pctr", "cohort_source", "primary_pctr", "metadata_text_pctr", "selected_pctr", "route"]].reset_index(drop=True),
    ], axis=1)
    route_output.to_parquet(COLD_START_PREDICTION_DIR / "cold_start_routes.parquet", index=False)
    route_output.groupby(["route", "cohort_source"], observed=True).agg(
        impressions=("click", "size"), ctr=("click", "mean"), mean_selected_pctr=("selected_pctr", "mean")
    ).reset_index().to_csv(COLD_START_TABLE_DIR / "fallback_route_summary.csv", index=False)

    # Primary calibrated model metrics for every entity cold-start slice.
    slice_rows = []
    all_mask = np.ones(len(validation), dtype=bool)
    for slice_name, mask in [("all", all_mask)] + [(name, flags[name].to_numpy()) for name in ENTITY_COLUMNS]:
        slice_rows.append(metrics_with_intervals(
            validation.loc[mask, "click"], primary_calibrated[mask], "catboost_calibrated_full",
            slice_name, float(mask.mean()),
        ))
    slice_table = pd.DataFrame(slice_rows)
    slice_table.to_csv(COLD_START_TABLE_DIR / "cold_start_slices.csv", index=False)

    prevalence = slice_table[slice_table["slice"] != "all"].copy()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(prevalence["slice"], prevalence["validation_share"], color="#4c72b0")
    for index, value in enumerate(prevalence["validation_share"]):
        ax.text(index, value, f"{value:.1%}\n(n={int(prevalence.iloc[index]['n']):,})", ha="center", va="bottom", fontsize=8)
    ax.set(title="Cold-start prevalence in final chronological validation", xlabel="Training-history flag", ylabel="Share of 206,889 validation impressions")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout(); fig.savefig(COLD_START_FIGURE_DIR / "cold_start_prevalence.png", dpi=160); plt.close(fig)

    model_predictions = {
        "global_ctr": global_pctr,
        "hierarchical_cohort_prior": cohort_pctr,
        "full_catboost_with_character_id": stage1["pctr_full"].to_numpy(),
        "catboost_without_character_signals": stage1["pctr_core"].to_numpy(),
        "catboost_structured_metadata_only": stage1["pctr_structured"].to_numpy(),
        "catboost_text_only": stage1["pctr_text"].to_numpy(),
        "catboost_metadata_text_no_character_id": metadata_text,
    }
    character_slices = {
        "all": all_mask,
        "unseen_character": flags["cold_character"].to_numpy(),
        "low_history_character_1_99": flags["low_history_character"].to_numpy(),
    }
    comparison_rows = []
    for slice_name, mask in character_slices.items():
        for model_name, predictions in model_predictions.items():
            comparison_rows.append(metrics_with_intervals(
                validation.loc[mask, "click"], predictions[mask], model_name, slice_name, float(mask.mean())
            ))
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(COLD_START_METRIC_DIR / "character_cold_start_metrics.csv", index=False)

    cold = comparison[comparison["slice"] == "unseen_character"].sort_values("log_loss", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(cold["model"], cold["log_loss"], color="#55a868")
    ax.errorbar(
        cold["log_loss"], np.arange(len(cold)),
        xerr=[cold["log_loss"] - cold["log_loss_ci_low"], cold["log_loss_ci_high"] - cold["log_loss"]],
        fmt="none", color="black", capsize=3,
    )
    ax.set(title=f"Unseen-character log loss with 95% bootstrap intervals (n={int(cold.iloc[0]['n']):,})", xlabel="Log loss", ylabel="Model / fallback")
    fig.tight_layout(); fig.savefig(COLD_START_FIGURE_DIR / "cold_character_model_comparison.png", dpi=160); plt.close(fig)

    history_rows = []
    history_models = {
        "full_catboost": model_predictions["full_catboost_with_character_id"],
        "without_character_signals": model_predictions["catboost_without_character_signals"],
        "metadata_text_no_id": metadata_text,
        "cohort_prior": cohort_pctr,
    }
    for bucket in ["0", "1-20", "21-99", "100+"]:
        mask = flags["character_history_bucket"].eq(bucket).to_numpy()
        for model_name, predictions in history_models.items():
            if mask.sum() == 0:
                continue
            row = probability_metrics(validation.loc[mask, "click"], predictions[mask], model_name, bucket)
            row["validation_share"] = float(mask.mean())
            history_rows.append(row)
    history_table = pd.DataFrame(history_rows)
    history_table.to_csv(COLD_START_METRIC_DIR / "performance_by_character_history.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    for model_name, group in history_table.groupby("model", sort=False):
        group = group.set_index("slice").reindex(["0", "1-20", "21-99", "100+"]).dropna(subset=["log_loss"])
        ax.plot(group.index, group["log_loss"], marker="o", label=model_name)
    ax.set(title="Performance by character training-history bucket", xlabel="Historical impressions before validation", ylabel="Log loss")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(COLD_START_FIGURE_DIR / "performance_by_character_history.png", dpi=160); plt.close(fig)

    character_history = training.groupby("character_id", observed=True)["click"].agg(["count", "sum", "mean"]).reset_index()
    character_history = character_history.rename(columns={"count": "training_impressions", "sum": "training_clicks", "mean": "training_ctr"})
    character_history["graduated"] = character_history["training_impressions"] >= 100
    character_history.to_csv(COLD_START_TABLE_DIR / "character_graduation.csv", index=False)
    pd.DataFrame([{
        "graduation_threshold_impressions": 100,
        "characters_with_history": len(character_history),
        "graduated_characters": int(character_history["graduated"].sum()),
        "graduated_share_of_characters": float(character_history["graduated"].mean()),
        "validation_impressions_on_graduated_characters": int(flags["character_graduated"].sum()),
        "validation_share_on_graduated_characters": float(flags["character_graduated"].mean()),
    }]).to_csv(COLD_START_TABLE_DIR / "graduation_summary.csv", index=False)

    # Preserve cohort provenance for auditing the fallback hierarchy.
    pd.DataFrame({"cohort_source": cohort_source}).value_counts().rename("validation_rows").reset_index().to_csv(
        COLD_START_TABLE_DIR / "cohort_fallback_sources.csv", index=False
    )
    print(slice_table[["slice", "n", "validation_share", "ctr", "log_loss", "roc_auc"]].to_string(index=False))
    print("\nUnseen-character comparison:")
    print(cold[["model", "n", "log_loss", "log_loss_ci_low", "log_loss_ci_high", "brier", "roc_auc"]].sort_values("log_loss").to_string(index=False))


if __name__ == "__main__":
    main()
