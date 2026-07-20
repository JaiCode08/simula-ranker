from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibrate import fit_calibrators
from src.config import FIGURE_DIR, METRIC_DIR, MODEL_DIR, PREDICTION_DIR, PREPARED_PATH, ensure_artifact_dirs
from src.data import read_prepared, split_masks
from src.features import FeatureBuilder
from src.metrics import probability_metrics
from src.train_catboost import VARIANTS, VARIANT_LABELS, controlled_comparison, train_model, train_variant


def main() -> None:
    ensure_artifact_dirs(); frame = read_prepared(PREPARED_PATH)
    fit_mask, calibration_mask, validation_mask = split_masks(frame)
    fit, calibration, validation = frame[fit_mask].copy(), frame[calibration_mask].copy(), frame[validation_mask].copy()
    builder = FeatureBuilder().fit(fit, include_text=True, all_characters=frame)
    builder.save(MODEL_DIR / "feature_builder.pkl")
    builder.text_encoder.save(MODEL_DIR / "character_text_encoder.pkl")

    vectors = builder.character_vectors.reset_index()
    metadata = fit[["character_id", "safety_tier", "creator_type"]].drop_duplicates("character_id")
    plot_data = vectors.merge(metadata, on="character_id", how="left")
    fig, ax = plt.subplots(figsize=(7, 6))
    for tier, group in plot_data.groupby("safety_tier"):
        ax.scatter(group.text_svd_00, group.text_svd_01, s=8, alpha=.45, label=tier)
    ax.set(title="Character text embedding (training characters)", xlabel="SVD component 1", ylabel="SVD component 2"); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "character_text_embedding.png", dpi=160); plt.close(fig)

    comparison = controlled_comparison(builder, fit, calibration)
    comparison.to_csv(METRIC_DIR / "catboost_model_selection.csv", index=False)
    best = comparison.loc[comparison.log_loss.idxmin()]
    params = {"depth": int(best.depth), "learning_rate": float(best.learning_rate), "l2_leaf_reg": float(best.l2_leaf_reg), "iterations": max(100, min(160, int(best.best_iteration) + 1))}

    ablation_rows, predictions = [], {}
    primary_model = None
    for variant in VARIANTS:
        path = MODEL_DIR / "catboost_primary.cbm" if variant == "full" else None
        model, pred, metrics = train_variant(builder, fit, calibration, validation, variant, params, path)
        ablation_rows.append(metrics); predictions[variant] = pred
        if variant == "full": primary_model = model
    ablations = pd.DataFrame(ablation_rows); ablations.to_csv(METRIC_DIR / "ablation_metrics.csv", index=False)

    x_cal, _ = builder.transform(calibration, "full")
    raw_cal = primary_model.predict_proba(x_cal)[:, 1]
    candidates = fit_calibrators(calibration.click.to_numpy(), raw_cal)
    calibration_rows = []
    for calibrator in candidates:
        row = probability_metrics(calibration.click, calibrator.predict(raw_cal), calibrator.method)
        row["evaluation_set"] = "calibration_selection"; calibration_rows.append(row)
    cal_table = pd.DataFrame(calibration_rows)
    # Conservative rule: isotonic must beat sigmoid on both log loss and Brier; otherwise sigmoid.
    sigmoid = cal_table[cal_table.model == "sigmoid"].iloc[0]; isotonic = cal_table[cal_table.model == "isotonic"].iloc[0]
    selected_method = "isotonic" if isotonic.log_loss < sigmoid.log_loss and isotonic.brier < sigmoid.brier else "sigmoid"
    calibrator = next(c for c in candidates if c.method == selected_method)
    joblib.dump(calibrator, MODEL_DIR / "calibrator.pkl")
    raw_val, calibrated_val = predictions["full"], calibrator.predict(predictions["full"])
    for name, pred in [("raw_final", raw_val), (f"{selected_method}_final", calibrated_val)]:
        row = probability_metrics(validation.click, pred, name); row["evaluation_set"] = "untouched_final_validation"; calibration_rows.append(row)
    pd.DataFrame(calibration_rows).to_csv(METRIC_DIR / "calibration_metrics.csv", index=False)

    output = pd.DataFrame({"impression_row_id": validation.impression_row_id, "id": validation.id, "hour_dt": validation.hour_dt, "click": validation.click, "raw_pctr": raw_val, "calibrated_pctr": calibrated_val})
    for variant, pred in predictions.items(): output[f"pctr_{variant}"] = pred
    output.to_parquet(PREDICTION_DIR / "validation_predictions.parquet", index=False)
    print(f"Selected {best.model}; calibration={selected_method}; validation log loss={probability_metrics(validation.click, calibrated_val, 'primary')['log_loss']:.6f}")


if __name__ == "__main__": main()
