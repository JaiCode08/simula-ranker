"""Measure temporal drift, test recency weighting, and simulate adaptive ranking."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss

from src.config import (
    DRIFT_FIGURE_DIR,
    DRIFT_HALF_LIVES_DAYS,
    DRIFT_METRIC_DIR,
    DRIFT_MODEL_DIR,
    DRIFT_POLICY_FATIGUE_WINDOW,
    DRIFT_POLICY_OPPORTUNITIES_PER_CONTEXT,
    DRIFT_POLICY_PCTR_GUARDRAIL,
    DRIFT_PREDICTION_DIR,
    DRIFT_SELECTION_FOLDS,
    DRIFT_TABLE_DIR,
    FINAL_SPLIT,
    METRIC_DIR,
    PREPARED_PATH,
    RANKING_TABLE_DIR,
    RANDOM_SEED,
    ensure_artifact_dirs,
)
from src.data import read_prepared, time_splits
from src.drift import (
    character_mix_summary,
    common_hour_daily_summary,
    conditional_ctr_summary,
    ctr_summary,
    recency_weights,
    simulate_exploration_fatigue,
    traffic_mix_drift,
)
from src.features import FeatureBuilder
from src.metrics import probability_metrics


MIX_FEATURES = ["character_id", "app_category", "site_category", "device_type", "C14"]
CONDITIONAL_FEATURES = ["app_category", "site_category", "banner_pos", "device_type", "safety_tier"]


def save_temporal_summaries(frame: pd.DataFrame) -> None:
    hourly = ctr_summary(frame, "h")
    daily = ctr_summary(frame, "D")
    common_daily, common_hours = common_hour_daily_summary(frame)
    training_end = pd.Timestamp(FINAL_SPLIT)
    mix = traffic_mix_drift(frame, training_end, MIX_FEATURES)
    character_mix = character_mix_summary(frame, training_end)
    conditional, decomposition = conditional_ctr_summary(frame, training_end, CONDITIONAL_FEATURES)

    hourly.to_csv(DRIFT_TABLE_DIR / "hourly_ctr.csv", index=False)
    daily.to_csv(DRIFT_TABLE_DIR / "daily_ctr.csv", index=False)
    common_daily.to_csv(DRIFT_TABLE_DIR / "daily_ctr_common_hours.csv", index=False)
    mix.to_csv(DRIFT_TABLE_DIR / "traffic_mix_drift.csv", index=False)
    character_mix.to_csv(DRIFT_TABLE_DIR / "character_mix_over_time.csv", index=False)
    conditional.to_csv(DRIFT_TABLE_DIR / "conditional_ctr.csv", index=False)
    decomposition.to_csv(DRIFT_TABLE_DIR / "ctr_drift_decomposition.csv", index=False)
    (DRIFT_TABLE_DIR / "common_hour_definition.json").write_text(
        json.dumps({
            "partial_date": str(frame["hour_dt"].dt.floor("D").max().date()),
            "hours_utc": [int(hour) for hour in common_hours],
            "reason": "The final date is partial; every day is compared on the hours observed that date.",
        }, indent=2),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(13, 5.5))
    x = hourly["period_start"]
    ax.plot(x, hourly["ctr"], color="#4c72b0", linewidth=1.3, label="Hourly CTR")
    ax.fill_between(x, hourly["ci_low"], hourly["ci_high"], color="#4c72b0", alpha=0.18, label="95% Wilson CI")
    ax.axvline(training_end, color="#c44e52", linestyle="--", label="Final validation starts")
    ax.set(title="Hourly CTR and impression-weighted uncertainty", xlabel="UTC hour", ylabel="CTR")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DRIFT_FIGURE_DIR / "hourly_ctr_with_ci.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = common_daily["period_start"]
    ax.plot(x, common_daily["ctr"], marker="o", color="#4c72b0")
    ax.fill_between(x, common_daily["ci_low"], common_daily["ci_high"], color="#4c72b0", alpha=0.2)
    ax.axvline(training_end, color="#c44e52", linestyle="--", label="Final validation starts (Oct 28 12:00)")
    hours_text = f"{min(common_hours):02d}:00–{max(common_hours):02d}:59 UTC"
    ax.set(title=f"Daily CTR on common hours ({hours_text})", xlabel="UTC date", ylabel="CTR")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DRIFT_FIGURE_DIR / "daily_ctr_common_hours.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    for feature, group in mix.groupby("feature", observed=True):
        ax.plot(group["date"], group["js_divergence_bits"], marker="o", label=feature)
    ax.axvline(training_end, color="#777777", linestyle="--", linewidth=1)
    ax.set(title="Daily traffic-mix divergence from pre-validation training", xlabel="UTC date", ylabel="Jensen–Shannon divergence (bits)")
    ax.grid(alpha=0.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(DRIFT_FIGURE_DIR / "js_divergence_by_feature.png", dpi=160)
    plt.close(fig)

    fig, left = plt.subplots(figsize=(11, 6))
    left.plot(character_mix["date"], character_mix["top_character_share"], marker="o", label="Top-1 share")
    left.plot(character_mix["date"], character_mix["top_10_character_share"], marker="o", label="Top-10 share")
    left.set(xlabel="UTC date", ylabel="Impression share", title="Character concentration and top-10 overlap over time")
    right = left.twinx()
    right.plot(character_mix["date"], character_mix["top_10_overlap_count"], color="#c44e52", marker="s", linestyle="--", label="Top-10 overlap")
    right.set_ylabel("Characters shared with training top 10")
    lines = left.lines + right.lines
    left.legend(lines, [line.get_label() for line in lines], loc="best")
    left.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(DRIFT_FIGURE_DIR / "character_mix_over_time.png", dpi=160)
    plt.close(fig)

    heatmap_source = conditional.copy()
    stable_labels = []
    for feature, group in heatmap_source.groupby("feature", observed=True):
        selected = group.groupby("cohort", observed=True)["impressions"].sum().nlargest(5).index
        stable_labels.extend(f"{feature}={cohort}" for cohort in selected)
    heatmap_source["label"] = heatmap_source["feature"] + "=" + heatmap_source["cohort"]
    pivot = heatmap_source[heatmap_source["label"].isin(stable_labels)].pivot(index="label", columns="date", values="ctr_change_vs_training")
    pivot = pivot.reindex(stable_labels)
    values = pivot.to_numpy(float)
    bound = max(0.01, float(np.nanquantile(np.abs(values), 0.95)))
    fig, ax = plt.subplots(figsize=(13, 11))
    image = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-bound, vmax=bound)
    ax.set_yticks(np.arange(len(pivot.index)), pivot.index)
    ax.set_xticks(np.arange(len(pivot.columns)), [str(value.date()) for value in pivot.columns], rotation=45, ha="right")
    ax.set(title="Conditional CTR change versus training cohort rate", xlabel="UTC date", ylabel="Stable high-volume cohort")
    fig.colorbar(image, ax=ax, label="CTR change")
    fig.tight_layout()
    fig.savefig(DRIFT_FIGURE_DIR / "conditional_ctr_heatmap.png", dpi=160)
    plt.close(fig)


def selected_params() -> dict:
    selection = pd.read_csv(METRIC_DIR / "catboost_model_selection.csv")
    best = selection.loc[selection["log_loss"].idxmin()]
    return {
        "depth": int(best["depth"]),
        "learning_rate": float(best["learning_rate"]),
        "l2_leaf_reg": float(best["l2_leaf_reg"]),
        "iterations": max(100, min(160, int(best["best_iteration"]) + 1)),
    }


def prediction_cache(path: Path, validation: pd.DataFrame) -> np.ndarray | None:
    if not path.is_file():
        return None
    saved = pd.read_parquet(path)
    if saved["impression_row_id"].tolist() != validation["impression_row_id"].tolist():
        return None
    if saved["click"].tolist() != validation["click"].tolist():
        return None
    predictions = saved["pctr"].to_numpy(float)
    return predictions if np.isfinite(predictions).all() and ((predictions >= 0) & (predictions <= 1)).all() else None


def train_strategy(
    x_train: pd.DataFrame,
    train: pd.DataFrame,
    categorical: list[str],
    x_validation: pd.DataFrame,
    params: dict,
    weights: np.ndarray | None,
    model_path: Path | None,
) -> tuple[np.ndarray, float]:
    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=RANDOM_SEED,
        allow_writing_files=False,
        thread_count=-1,
        verbose=False,
        **params,
    )
    started = time.perf_counter()
    model.fit(x_train, train["click"], cat_features=categorical, sample_weight=weights)
    seconds = time.perf_counter() - started
    predictions = model.predict_proba(x_validation)[:, 1]
    if model_path is not None:
        model.save_model(model_path)
    return predictions, seconds


def evaluate_adaptation(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    params = selected_params()
    split_map = {split.name: split for split in time_splits()}
    strategy_names = ["equal_weight", *[f"recency_{half_life}d" for half_life in DRIFT_HALF_LIVES_DAYS]]
    rows: list[dict] = []

    for split_name in DRIFT_SELECTION_FOLDS:
        split = split_map[split_name]
        train = frame[frame["hour_dt"] < split.train_end].copy()
        validation_mask = frame["hour_dt"].ge(split.validation_start)
        if split.validation_end is not None:
            validation_mask &= frame["hour_dt"].lt(split.validation_end)
        validation = frame[validation_mask].copy()
        cached = {
            strategy: prediction_cache(DRIFT_PREDICTION_DIR / f"adaptation_{split_name}_{strategy}.parquet", validation)
            for strategy in strategy_names
        }
        needs_training = [strategy for strategy, predictions in cached.items() if predictions is None]
        x_train = x_validation = builder = None
        categorical: list[str] = []
        if needs_training:
            builder = FeatureBuilder().fit(train, include_text=True, all_characters=frame)
            x_train, categorical = builder.transform(train, "full")
            x_validation, _ = builder.transform(validation, "full")
        for strategy in strategy_names:
            predictions = cached[strategy]
            seconds = 0.0
            if predictions is None:
                half_life = None if strategy == "equal_weight" else int(strategy.removeprefix("recency_").removesuffix("d"))
                weights = None if half_life is None else recency_weights(train["hour_dt"], split.train_end, half_life)
                predictions, seconds = train_strategy(x_train, train, categorical, x_validation, params, weights, None)
                pd.DataFrame({
                    "impression_row_id": validation["impression_row_id"],
                    "click": validation["click"],
                    "pctr": predictions,
                }).to_parquet(DRIFT_PREDICTION_DIR / f"adaptation_{split_name}_{strategy}.parquet", index=False)
            row = probability_metrics(validation["click"], predictions, strategy, split_name)
            half_life = None if strategy == "equal_weight" else int(strategy.removeprefix("recency_").removesuffix("d"))
            if half_life is None:
                effective_n = float(len(train))
                minimum_weight = maximum_weight = 1.0
            else:
                weights = recency_weights(train["hour_dt"], split.train_end, half_life)
                effective_n = float(weights.sum() ** 2 / np.square(weights).sum())
                minimum_weight, maximum_weight = float(weights.min()), float(weights.max())
            row.update({
                "phase": "half_life_selection",
                "half_life_days": half_life,
                "train_rows": len(train),
                "validation_start": split.validation_start,
                "validation_end_exclusive": split.validation_end,
                "effective_training_rows": effective_n,
                "minimum_weight": minimum_weight,
                "maximum_weight": maximum_weight,
                "train_seconds": seconds,
                **params,
            })
            rows.append(row)
        del x_train, x_validation, builder, train, validation
        gc.collect()

    selection_rows = pd.DataFrame(rows)
    recency_selection = selection_rows[selection_rows["half_life_days"].notna()]
    selection_summary = recency_selection.groupby(["model", "half_life_days"], observed=True).agg(
        folds=("slice", "nunique"),
        mean_log_loss=("log_loss", "mean"),
        mean_roc_auc=("roc_auc", "mean"),
        mean_brier=("brier", "mean"),
        mean_ece_15=("ece_15", "mean"),
    ).reset_index().sort_values("mean_log_loss")
    selected = selection_summary.iloc[0]
    selected_half_life = int(selected["half_life_days"])
    selection_summary["selected"] = selection_summary["half_life_days"].eq(selected_half_life)
    selection_summary.to_csv(DRIFT_METRIC_DIR / "adaptation_selection.csv", index=False)

    final_split = split_map["final"]
    train = frame[frame["hour_dt"] < final_split.train_end].copy()
    validation = frame[frame["hour_dt"] >= final_split.validation_start].copy()
    final_strategies = ["equal_weight", f"recency_{selected_half_life}d"]
    cached = {
        strategy: prediction_cache(DRIFT_PREDICTION_DIR / f"adaptation_final_{strategy}.parquet", validation)
        for strategy in final_strategies
    }
    required_models = [strategy for strategy in final_strategies if not (DRIFT_MODEL_DIR / f"catboost_final_{strategy}.cbm").is_file()]
    needs_training = [strategy for strategy, predictions in cached.items() if predictions is None or strategy in required_models]
    x_train = x_validation = builder = None
    categorical: list[str] = []
    if needs_training:
        builder = FeatureBuilder().fit(train, include_text=True, all_characters=frame)
        x_train, categorical = builder.transform(train, "full")
        x_validation, _ = builder.transform(validation, "full")
        joblib.dump(builder, DRIFT_MODEL_DIR / "feature_builder_final.pkl")
    final_predictions: dict[str, np.ndarray] = {}
    for strategy in final_strategies:
        predictions = cached[strategy]
        seconds = 0.0
        model_path = DRIFT_MODEL_DIR / f"catboost_final_{strategy}.cbm"
        if predictions is None or not model_path.is_file():
            half_life = None if strategy == "equal_weight" else selected_half_life
            weights = None if half_life is None else recency_weights(train["hour_dt"], final_split.train_end, half_life)
            predictions, seconds = train_strategy(x_train, train, categorical, x_validation, params, weights, model_path)
            pd.DataFrame({
                "impression_row_id": validation["impression_row_id"],
                "click": validation["click"],
                "pctr": predictions,
            }).to_parquet(DRIFT_PREDICTION_DIR / f"adaptation_final_{strategy}.parquet", index=False)
        final_predictions[strategy] = predictions
        row = probability_metrics(validation["click"], predictions, strategy, "final")
        half_life = None if strategy == "equal_weight" else selected_half_life
        weights = np.ones(len(train)) if half_life is None else recency_weights(train["hour_dt"], final_split.train_end, half_life)
        row.update({
            "phase": "untouched_final_validation",
            "half_life_days": half_life,
            "train_rows": len(train),
            "validation_start": final_split.validation_start,
            "validation_end_exclusive": final_split.validation_end,
            "effective_training_rows": float(weights.sum() ** 2 / np.square(weights).sum()),
            "minimum_weight": float(weights.min()),
            "maximum_weight": float(weights.max()),
            "train_seconds": seconds,
            **params,
        })
        rows.append(row)

    metrics = pd.DataFrame(rows).drop(columns="train_seconds")
    metrics.to_csv(DRIFT_METRIC_DIR / "adaptation_metrics.csv", index=False)
    combined = pd.DataFrame({
        "impression_row_id": validation["impression_row_id"],
        "hour_dt": validation["hour_dt"],
        "click": validation["click"],
        "pctr_equal_weight": final_predictions["equal_weight"],
        f"pctr_recency_{selected_half_life}d": final_predictions[f"recency_{selected_half_life}d"],
    })
    combined.to_parquet(DRIFT_PREDICTION_DIR / "adaptation_final_validation.parquet", index=False)

    daily_rows = []
    for model, predictions in final_predictions.items():
        temporary = validation[["hour_dt", "click"]].copy()
        temporary["pctr"] = predictions
        for date, group in temporary.groupby(temporary["hour_dt"].dt.floor("D"), observed=True):
            daily_rows.append({
                "date": date,
                "model": model,
                "n": len(group),
                "ctr": float(group["click"].mean()),
                "log_loss": float(log_loss(group["click"], group["pctr"], labels=[0, 1])),
            })
    daily_metrics = pd.DataFrame(daily_rows)
    daily_metrics.to_csv(DRIFT_METRIC_DIR / "adaptation_daily_logloss.csv", index=False)

    final_metrics = metrics[metrics["phase"] == "untouched_final_validation"].copy()
    display_metrics = [("log_loss", "Log loss", False), ("roc_auc", "ROC-AUC", True), ("brier", "Brier score", False), ("ece_15", "ECE (15 bins)", False)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (column, title, _) in zip(axes.flat, display_metrics):
        bars = ax.bar(final_metrics["model"], final_metrics[column], color=["#4c72b0", "#55a868"])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=15)
        ax.bar_label(bars, fmt="%.4f", padding=2)
        lower = max(0, float(final_metrics[column].min()) * 0.97)
        upper = float(final_metrics[column].max()) * 1.03
        ax.set_ylim(lower, upper)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"Final adaptation comparison (selected half-life: {selected_half_life} days)")
    fig.tight_layout()
    fig.savefig(DRIFT_FIGURE_DIR / "adaptation_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for model, group in daily_metrics.groupby("model", observed=True):
        ax.plot(group["date"], group["log_loss"], marker="o", label=model)
    ax.set(title="Daily log loss in untouched final validation", xlabel="UTC date", ylabel="Log loss")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DRIFT_FIGURE_DIR / "adaptation_daily_logloss.png", dpi=160)
    plt.close(fig)
    return metrics, selection_summary


def evaluate_policy_simulation() -> pd.DataFrame:
    candidate_sets = {}
    for number in range(1, 4):
        table = pd.read_csv(RANKING_TABLE_DIR / f"example_ranking_{number}.csv")
        candidate_sets[f"example_{number}"] = table.loc[
            table["eligible"].astype(bool),
            ["candidate_id", "pctr", "candidate_history_count"],
        ].copy()
    metrics, selections = simulate_exploration_fatigue(
        candidate_sets,
        opportunities_per_context=DRIFT_POLICY_OPPORTUNITIES_PER_CONTEXT,
        fatigue_window=DRIFT_POLICY_FATIGUE_WINDOW,
        pctr_guardrail=DRIFT_POLICY_PCTR_GUARDRAIL,
    )
    metrics["candidate_source"] = "Stage 2 synthetic ranking demonstrations"
    metrics["counterfactual_outcomes_available"] = False
    metrics.to_csv(DRIFT_METRIC_DIR / "exploration_fatigue_metrics.csv", index=False)
    selections.to_csv(DRIFT_TABLE_DIR / "exploration_fatigue_selections.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = ["#4c72b0", "#55a868"]
    for color, row in zip(colors, metrics.itertuples()):
        ax.scatter(row.exposure_hhi, row.average_selected_pctr, s=140, color=color, label=row.policy)
        ax.annotate(row.policy, (row.exposure_hhi, row.average_selected_pctr), xytext=(7, 6), textcoords="offset points")
    baseline_pctr = metrics.loc[metrics["policy"] == "baseline_pctr", "average_selected_pctr"].iloc[0]
    ax.axhline(baseline_pctr * (1 - DRIFT_POLICY_PCTR_GUARDRAIL), color="#c44e52", linestyle="--", label="1% pCTR guardrail")
    ax.set(title="Simulated selected pCTR versus candidate exposure concentration", xlabel="Exposure HHI (lower is less concentrated)", ylabel="Average selected calibrated pCTR")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DRIFT_FIGURE_DIR / "ctr_vs_exposure_concentration.png", dpi=160)
    plt.close(fig)
    return metrics


def main() -> None:
    ensure_artifact_dirs()
    frame = read_prepared(PREPARED_PATH)
    save_temporal_summaries(frame)
    adaptation, selection = evaluate_adaptation(frame)
    policy = evaluate_policy_simulation()
    print("\nSelected half-life:")
    print(selection[["half_life_days", "mean_log_loss", "selected"]].to_string(index=False))
    print("\nFinal adaptation metrics:")
    print(adaptation.loc[adaptation["phase"] == "untouched_final_validation", ["model", "n", "log_loss", "roc_auc", "brier", "ece_15"]].to_string(index=False))
    print("\nPolicy simulation:")
    print(policy[["policy", "average_selected_pctr", "relative_pctr_change_vs_baseline", "repeated_selection_share", "exposure_hhi", "unique_candidates_selected", "success_under_guardrail"]].to_string(index=False))


if __name__ == "__main__":
    main()
