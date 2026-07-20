"""Leakage-safe temporal drift summaries and a bounded policy simulation."""
from __future__ import annotations

from collections import Counter, deque
import hashlib
from math import log

import numpy as np
import pandas as pd


def binomial_interval(clicks: int, impressions: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval for a binomial click rate."""
    if impressions <= 0:
        return np.nan, np.nan
    p = clicks / impressions
    denominator = 1 + z**2 / impressions
    center = (p + z**2 / (2 * impressions)) / denominator
    margin = z * np.sqrt(p * (1 - p) / impressions + z**2 / (4 * impressions**2)) / denominator
    return float(max(0, center - margin)), float(min(1, center + margin))


def ctr_summary(frame: pd.DataFrame, period: str) -> pd.DataFrame:
    grouped = frame.groupby(frame["hour_dt"].dt.floor(period), observed=True)["click"].agg(["size", "sum", "mean"])
    grouped.columns = ["impressions", "clicks", "ctr"]
    intervals = [binomial_interval(int(row.clicks), int(row.impressions)) for row in grouped.itertuples()]
    grouped["ci_low"] = [value[0] for value in intervals]
    grouped["ci_high"] = [value[1] for value in intervals]
    return grouped.reset_index().rename(columns={"hour_dt": "period_start"})


def common_hour_daily_summary(frame: pd.DataFrame) -> tuple[pd.DataFrame, tuple[int, ...]]:
    """Compare every day on the hours observed on the final partial day."""
    dates = frame["hour_dt"].dt.floor("D")
    final_date = dates.max()
    common_hours = tuple(sorted(frame.loc[dates == final_date, "hour_dt"].dt.hour.unique().astype(int)))
    if not common_hours:
        raise ValueError("No hours found on final date")
    comparable = frame[frame["hour_dt"].dt.hour.isin(common_hours)].copy()
    result = ctr_summary(comparable, "D")
    result["comparison_hours_utc"] = ",".join(f"{hour:02d}" for hour in common_hours)
    result["is_partial_final_day"] = result["period_start"].eq(final_date)
    return result, common_hours


def jensen_shannon_divergence(reference: pd.Series, current: pd.Series) -> float:
    """Jensen-Shannon divergence in bits over the union of categories."""
    categories = reference.index.union(current.index)
    p = reference.reindex(categories, fill_value=0).to_numpy(float)
    q = current.reindex(categories, fill_value=0).to_numpy(float)
    p = p / p.sum()
    q = q / q.sum()
    midpoint = 0.5 * (p + q)

    def kl(left: np.ndarray, right: np.ndarray) -> float:
        mask = left > 0
        return float(np.sum(left[mask] * np.log2(left[mask] / right[mask])))

    return 0.5 * kl(p, midpoint) + 0.5 * kl(q, midpoint)


def traffic_mix_drift(frame: pd.DataFrame, training_end: pd.Timestamp, features: list[str]) -> pd.DataFrame:
    training = frame[frame["hour_dt"] < training_end]
    dates = frame["hour_dt"].dt.floor("D")
    rows: list[dict] = []
    for feature in features:
        train_values = training[feature].astype(str)
        train_distribution = train_values.value_counts(normalize=True, dropna=False)
        known = set(train_distribution.index)
        for date, group in frame.groupby(dates, observed=True):
            values = group[feature].astype(str)
            rows.append({
                "date": date,
                "feature": feature,
                "impressions": len(group),
                "js_divergence_bits": jensen_shannon_divergence(train_distribution, values.value_counts(normalize=True, dropna=False)),
                "unseen_category_rate": float((~values.isin(known)).mean()),
                "unique_categories": int(values.nunique(dropna=False)),
            })
    return pd.DataFrame(rows)


def character_mix_summary(frame: pd.DataFrame, training_end: pd.Timestamp, top_k: int = 10) -> pd.DataFrame:
    training = frame[frame["hour_dt"] < training_end]
    training_top = set(training["character_id"].astype(str).value_counts().head(top_k).index)
    rows = []
    for date, group in frame.groupby(frame["hour_dt"].dt.floor("D"), observed=True):
        counts = group["character_id"].astype(str).value_counts()
        daily_top = set(counts.head(top_k).index)
        rows.append({
            "date": date,
            "impressions": len(group),
            "unique_characters": int(len(counts)),
            "top_character_share": float(counts.iloc[0] / len(group)),
            f"top_{top_k}_character_share": float(counts.head(top_k).sum() / len(group)),
            f"top_{top_k}_overlap_count": int(len(training_top & daily_top)),
            f"top_{top_k}_jaccard": float(len(training_top & daily_top) / len(training_top | daily_top)),
            "top_character_id": str(counts.index[0]),
        })
    return pd.DataFrame(rows)


def conditional_ctr_summary(
    frame: pd.DataFrame,
    training_end: pd.Timestamp,
    features: list[str],
    top_k: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    training = frame[frame["hour_dt"] < training_end]
    training_ctr = float(training["click"].mean())
    dates = frame["hour_dt"].dt.floor("D")
    cohort_rows: list[dict] = []
    decomposition_rows: list[dict] = []
    for feature in features:
        train_values = training[feature].astype(str)
        stable = train_values.value_counts().head(top_k).index
        rate_map = training.assign(_cohort=train_values).groupby("_cohort", observed=True)["click"].mean()
        for date, group in frame.groupby(dates, observed=True):
            values = group[feature].astype(str)
            expected = values.map(rate_map).fillna(training_ctr).to_numpy(float)
            observed_ctr = float(group["click"].mean())
            expected_ctr = float(expected.mean())
            decomposition_rows.append({
                "date": date,
                "feature": feature,
                "impressions": len(group),
                "training_ctr": training_ctr,
                "observed_ctr": observed_ctr,
                "expected_ctr_from_current_mix": expected_ctr,
                "mix_effect": expected_ctr - training_ctr,
                "within_cohort_effect": observed_ctr - expected_ctr,
                "total_change": observed_ctr - training_ctr,
            })
            for cohort in stable:
                subset = group[values == cohort]
                if subset.empty:
                    continue
                low, high = binomial_interval(int(subset["click"].sum()), len(subset))
                cohort_rows.append({
                    "date": date,
                    "feature": feature,
                    "cohort": str(cohort),
                    "impressions": len(subset),
                    "clicks": int(subset["click"].sum()),
                    "ctr": float(subset["click"].mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "training_cohort_ctr": float(rate_map.loc[cohort]),
                    "ctr_change_vs_training": float(subset["click"].mean() - rate_map.loc[cohort]),
                })
    return pd.DataFrame(cohort_rows), pd.DataFrame(decomposition_rows)


def recency_weights(hours: pd.Series, train_end: pd.Timestamp, half_life_days: float) -> np.ndarray:
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    age_days = ((train_end - hours).dt.total_seconds() / 86_400).clip(lower=0).to_numpy(float)
    weights = np.exp(-log(2) * age_days / half_life_days)
    return weights / weights.mean()


def fatigue_multiplier(exposures: int) -> float:
    return {0: 1.0, 1: 0.95, 2: 0.85, 3: 0.70}.get(int(exposures), 0.50)


def deterministic_exploration_bonus(
    request_id: str,
    candidate_id: str,
    history_count: int,
    *,
    seed: int = 42,
    beta: float = 0.01,
    cap: float = 0.02,
    share: float = 0.10,
) -> float:
    digest = hashlib.sha256(f"{seed}|{request_id}|{candidate_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    if bucket >= share:
        return 0.0
    return float(min(cap, beta / np.sqrt(max(0, int(history_count)) + 1)))


def _policy_metrics(selections: pd.DataFrame, policy: str) -> dict:
    counts = selections["candidate_id"].value_counts()
    shares = counts / len(selections)
    repeated = selections.groupby("context_id", observed=True)["candidate_id"].transform(lambda values: values.eq(values.shift()))
    return {
        "policy": policy,
        "simulated": True,
        "selection_events": len(selections),
        "average_selected_pctr": float(selections["pctr"].mean()),
        "repeated_selection_share": float(repeated.mean()),
        "exposure_hhi": float(np.square(shares).sum()),
        "top_candidate_exposure_share": float(shares.max()),
        "unique_candidates_selected": int(len(counts)),
    }


def simulate_exploration_fatigue(
    candidate_sets: dict[str, pd.DataFrame],
    opportunities_per_context: int = 200,
    fatigue_window: int = 12,
    pctr_guardrail: float = 0.01,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate baseline and adaptive choices with a cumulative pCTR-loss budget."""
    if not 0 <= pctr_guardrail < 1:
        raise ValueError("pctr_guardrail must be in [0, 1)")
    baseline_rows: list[dict] = []
    adaptive_rows: list[dict] = []
    baseline_total = 0.0
    adaptive_total = 0.0
    recent = {context_id: deque(maxlen=fatigue_window) for context_id in candidate_sets}
    for opportunity in range(opportunities_per_context):
        for context_id, raw_candidates in candidate_sets.items():
            candidates = raw_candidates.sort_values("candidate_id").reset_index(drop=True)
            baseline = candidates.loc[candidates["pctr"].idxmax()]
            baseline_total += float(baseline["pctr"])
            request_id = f"drift_sim_{context_id}_{opportunity:04d}"
            exposure_counts = Counter(recent[context_id])
            scored = candidates.copy()
            scored["fatigue_multiplier"] = scored["candidate_id"].map(lambda candidate: fatigue_multiplier(exposure_counts[candidate]))
            scored["exploration_bonus"] = scored.apply(
                lambda row: deterministic_exploration_bonus(
                    request_id, str(row["candidate_id"]), int(row["candidate_history_count"])
                ),
                axis=1,
            )
            scored["adaptive_score"] = scored["pctr"] * scored["fatigue_multiplier"] + scored["exploration_bonus"]
            proposed = scored.sort_values(["adaptive_score", "candidate_id"], ascending=[False, True]).iloc[0]
            allowed_total = baseline_total * (1 - pctr_guardrail)
            selected = proposed if adaptive_total + float(proposed["pctr"]) >= allowed_total else baseline
            adaptive_total += float(selected["pctr"])
            recent[context_id].append(str(selected["candidate_id"]))
            baseline_rows.append({"policy": "baseline_pctr", "context_id": context_id, "opportunity": opportunity, "candidate_id": baseline["candidate_id"], "pctr": baseline["pctr"]})
            adaptive_rows.append({
                "policy": "adaptive_fatigue_exploration",
                "context_id": context_id,
                "opportunity": opportunity,
                "candidate_id": selected["candidate_id"],
                "pctr": selected["pctr"],
                "proposed_candidate_id": proposed["candidate_id"],
                "guardrail_fallback": bool(selected["candidate_id"] != proposed["candidate_id"]),
                "fatigue_multiplier": float(scored.loc[scored["candidate_id"] == selected["candidate_id"], "fatigue_multiplier"].iloc[0]),
                "exploration_bonus": float(scored.loc[scored["candidate_id"] == selected["candidate_id"], "exploration_bonus"].iloc[0]),
            })
    selections = pd.concat([pd.DataFrame(baseline_rows), pd.DataFrame(adaptive_rows)], ignore_index=True)
    metrics = pd.DataFrame([
        _policy_metrics(pd.DataFrame(baseline_rows), "baseline_pctr"),
        _policy_metrics(pd.DataFrame(adaptive_rows), "adaptive_fatigue_exploration"),
    ])
    baseline_pctr = float(metrics.loc[metrics["policy"] == "baseline_pctr", "average_selected_pctr"].iloc[0])
    metrics["relative_pctr_change_vs_baseline"] = metrics["average_selected_pctr"] / baseline_pctr - 1
    adaptive = metrics[metrics["policy"] == "adaptive_fatigue_exploration"].iloc[0]
    baseline = metrics[metrics["policy"] == "baseline_pctr"].iloc[0]
    success = (
        adaptive["relative_pctr_change_vs_baseline"] >= -pctr_guardrail - 1e-12
        and (
            adaptive["repeated_selection_share"] < baseline["repeated_selection_share"]
            or adaptive["exposure_hhi"] < baseline["exposure_hhi"]
        )
    )
    metrics["success_under_guardrail"] = metrics["policy"].eq("adaptive_fatigue_exploration") & bool(success)
    metrics["pctr_guardrail"] = pctr_guardrail
    return metrics, selections
