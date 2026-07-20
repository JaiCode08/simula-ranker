"""Package the serving sketch and benchmark warm end-to-end ranking latency."""
from __future__ import annotations

from dataclasses import asdict
import gc
import hashlib
import json
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.config import (
    CALIBRATION_VERSION,
    DATASET_DIR,
    FEATURE_VERSION,
    MODEL_DIR,
    MODEL_VERSION,
    PREPARED_PATH,
    PRODUCTION_FIGURE_DIR,
    PRODUCTION_TABLE_DIR,
    RANDOM_SEED,
    RANKING_POLICY_VERSION,
    SERVING_BENCHMARK_REPETITIONS,
    SERVING_BENCHMARK_WARMUP,
    SERVING_CANDIDATE_COUNTS,
    SERVING_P99_TARGET_MS,
    SHARED_FIGURE_DIR,
    SHARED_METRIC_DIR,
    ensure_artifact_dirs,
)
from src.ranker import CANDIDATE_FEATURES, RankingConfig, SHARED_SURFACE_FEATURES, load_character_catalog
from src.serving_demo import (
    InMemoryCandidateStore,
    InMemoryCounterStore,
    ServingConfig,
    ServingVersions,
    build_service_from_artifacts,
)


class SerializingDecisionLogger:
    """Measures serialization/enqueue work without disk I/O in the hot path."""

    def __init__(self) -> None:
        self.last_event_json = ""

    def log(self, event: dict) -> None:
        self.last_event_json = json.dumps(event, separators=(",", ":"), ensure_ascii=False)


def json_safe(value):
    if isinstance(value, (set, frozenset, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_serving_feature_builder() -> None:
    """Strip the text transformer from the hot-path builder before packaging."""
    builder = joblib.load(MODEL_DIR / "feature_builder.pkl")
    builder.text_encoder = None
    joblib.dump(builder, MODEL_DIR / "feature_builder_serving.pkl")


def build_candidates(frame: pd.DataFrame, count: int) -> list[dict]:
    bundles = frame.drop_duplicates(CANDIDATE_FEATURES).head(count)
    if len(bundles) != count:
        raise RuntimeError(f"Expected {count} distinct candidate bundles, found {len(bundles)}")
    candidates = []
    for index, (_, row) in enumerate(bundles.iterrows()):
        candidate = {column: json_safe(row[column]) for column in CANDIDATE_FEATURES}
        candidate.update({
            "candidate_id": f"benchmark_candidate_{index:03d}",
            "campaign_id": f"benchmark_campaign_{index % 20:02d}",
            "creative_id": f"benchmark_creative_{index:03d}",
            "advertiser_id": f"benchmark_advertiser_{index % 15:02d}",
            "ad_safety_tier": "sfw",
            "active": True,
            "budget_exhausted": False,
            "targeting_match": True,
            "advertiser_blocked": False,
            "creative_size_valid": True,
            "quality_multiplier": 1.0,
            "candidate_history_count": index * 10,
        })
        candidates.append(candidate)
    return candidates


def benchmark(frame: pd.DataFrame, catalog: pd.DataFrame, versions: ServingVersions) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    context_row = frame[(frame["safety_tier"] == "mature") & (frame["conversation_turn"] >= 2)].iloc[-1]
    context = {column: json_safe(context_row[column]) for column in SHARED_SURFACE_FEATURES}
    context.update({
        "character_id": str(context_row["character_id"]),
        "conversation_turn": int(context_row["conversation_turn"]),
        "hour_dt": context_row["hour_dt"],
        "allowed_banner_positions": [0, 1, 2, 3, 4, 5, 7],
    })
    all_candidates = build_candidates(frame, max(SERVING_CANDIDATE_COUNTS))
    summaries = []
    run_rows = []
    sample_event = None
    shared_scorer = None
    for candidate_count in SERVING_CANDIDATE_COUNTS:
        candidates = all_candidates[:candidate_count]
        state = {
            candidate["candidate_id"]: {
                "actual_spend_fraction": 0.5,
                "expected_time_fraction": 0.5,
                "user_campaign_impressions_24h": 0,
                "user_creative_impressions_24h": 0,
                "user_character_campaign_impressions_24h": 0,
            }
            for candidate in candidates
        }
        logger = SerializingDecisionLogger()
        service = build_service_from_artifacts(
            model_dir=MODEL_DIR,
            character_catalog=catalog,
            candidate_store=InMemoryCandidateStore(candidates),
            counter_store=InMemoryCounterStore(state),
            logger=logger,
            versions=versions,
            ranking_config=RankingConfig(random_seed=RANDOM_SEED),
            serving_config=ServingConfig(house_ad_id="house_ad"),
        )
        if shared_scorer is None:
            shared_scorer = service.primary_ranker.scorer
        else:
            # Production workers load one model bundle once. Reuse it across
            # candidate-count cases rather than measuring repeated loading.
            service.primary_ranker.scorer = shared_scorer
        if service.primary_ranker.scorer.feature_builder.text_encoder is not None:
            raise RuntimeError("Online text encoder must be disabled in the production scorer")

        for index in range(SERVING_BENCHMARK_WARMUP):
            service.serve(context, request_id=f"warmup_{candidate_count}_{index}", exploration_enabled=False)
        gc.collect()
        latencies = []
        component_rows = []
        for index in range(SERVING_BENCHMARK_REPETITIONS):
            started = time.perf_counter_ns()
            response = service.serve(context, request_id=f"benchmark_{candidate_count}_{index}", exploration_enabled=False)
            elapsed = (time.perf_counter_ns() - started) / 1_000_000
            latencies.append(elapsed)
            components = response["latency_ms"]
            component_rows.append(components)
            run_rows.append({
                "candidate_count": candidate_count,
                "repetition": index,
                "latency_ms": elapsed,
                "retrieval_ms": components["candidate_retrieval"],
                "counter_lookup_ms": components["counter_lookup"],
                "ranking_ms": components["ranking"],
                "chosen_candidate_id": response["chosen"]["candidate_id"],
            })
        tracemalloc.start()
        service.serve(context, request_id=f"memory_{candidate_count}", exploration_enabled=False)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        values = np.asarray(latencies, dtype=float)
        components = pd.DataFrame(component_rows)
        summary = {
            "candidate_count": candidate_count,
            "warmup_requests": SERVING_BENCHMARK_WARMUP,
            "measured_requests": SERVING_BENCHMARK_REPETITIONS,
            "median_latency_ms": float(np.quantile(values, 0.50)),
            "p95_latency_ms": float(np.quantile(values, 0.95)),
            "p99_latency_ms": float(np.quantile(values, 0.99)),
            "mean_latency_ms": float(values.mean()),
            "throughput_requests_per_second_single_worker": float(1000 / values.mean()),
            "retrieval_p99_ms": float(np.quantile(components["candidate_retrieval"], 0.99)),
            "counter_lookup_p99_ms": float(np.quantile(components["counter_lookup"], 0.99)),
            "ranking_p99_ms": float(np.quantile(components["ranking"], 0.99)),
            "peak_python_allocation_mb": float(peak_bytes / 1024**2),
            "p99_target_ms": SERVING_P99_TARGET_MS,
            "meets_p99_target": bool(np.quantile(values, 0.99) < SERVING_P99_TARGET_MS),
            "benchmark_scope": "warm in-process Python; retrieval/counters in memory; decision log serialized, not sent over network",
        }
        summaries.append(summary)
        if candidate_count == max(SERVING_CANDIDATE_COUNTS):
            sample_event = json.loads(logger.last_event_json)
    return pd.DataFrame(summaries), pd.DataFrame(run_rows), sample_event


def save_benchmark_figure(metrics: pd.DataFrame) -> None:
    positions = np.arange(len(metrics))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10, 6))
    for offset, column, label, color in [
        (-width, "median_latency_ms", "Median", "#4c72b0"),
        (0, "p95_latency_ms", "p95", "#55a868"),
        (width, "p99_latency_ms", "p99", "#c44e52"),
    ]:
        bars = ax.bar(positions + offset, metrics[column], width, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
    ax.axhline(SERVING_P99_TARGET_MS, color="black", linestyle="--", label="50 ms p99 target")
    ax.set_xticks(positions, metrics["candidate_count"].astype(str))
    ax.set(title="Warm local end-to-end ranking latency", xlabel="Eligible candidate count", ylabel="Latency (ms)")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(SHARED_FIGURE_DIR / "inference_latency_by_candidates.png", dpi=160)
    plt.close(fig)


def add_box(ax, x, y, width, height, text, color):
    box = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.02", facecolor=color, edgecolor="#333333", linewidth=1.2)
    ax.add_patch(box)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9)
    return (x, y, width, height)


def arrow(ax, start, end, *, style="-"):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 1.4, "linestyle": style})


def save_architecture_diagram() -> None:
    fig, ax = plt.subplots(figsize=(16, 8.5))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(0.2, 8.55, "Online serving path (<50 ms p99 target)", fontsize=14, weight="bold")
    online = [
        ("Request\nservice", 0.3, "#dbe9f6"),
        ("Candidate\nstore", 2.4, "#dbe9f6"),
        ("Eligibility\nengine", 4.5, "#f8e4c4"),
        ("Feature cache +\ncounter store", 6.6, "#d9f0d3"),
        ("In-memory model +\ncalibrator", 8.9, "#eadcf3"),
        ("Ranking policy", 11.3, "#f8e4c4"),
        ("Response", 13.6, "#dbe9f6"),
    ]
    boxes = []
    for text, x, color in online:
        boxes.append(add_box(ax, x, 7.1, 1.7, 0.85, text, color))
    for left, right in zip(boxes, boxes[1:]):
        arrow(ax, (left[0] + left[2], left[1] + left[3] / 2), (right[0], right[1] + right[3] / 2))

    ax.text(0.2, 5.7, "Decision logging and offline feedback loop", fontsize=14, weight="bold")
    offline_specs = [
        ("Ranking logs\nfull candidate set", 0.8),
        ("Event store", 3.2),
        ("Click join", 5.4),
        ("Offline training +\ndrift evaluation", 7.6),
        ("Model registry", 10.2),
        ("Validated model\ndeployment", 12.5),
    ]
    offline = [add_box(ax, x, 3.65, 1.8, 0.85, text, "#eeeeee") for text, x in offline_specs]
    for left, right in zip(offline, offline[1:]):
        arrow(ax, (left[0] + left[2], left[1] + left[3] / 2), (right[0], right[1] + right[3] / 2))
    policy = boxes[5]
    logs = offline[0]
    arrow(ax, (policy[0] + policy[2] / 2, policy[1]), (logs[0] + logs[2] / 2, logs[1] + logs[3]))
    deployment = offline[-1]
    model = boxes[4]
    arrow(ax, (deployment[0] + deployment[2] / 2, deployment[1] + deployment[3]), (model[0] + model[2] / 2, model[1]), style="--")

    notes = (
        "Fallbacks: model → hierarchical priors  |  counters unavailable → neutral pacing/fatigue\n"
        "missing character metadata → unknown tokens  |  missing safety → fail closed  |  empty eligible set → house ad/no ad"
    )
    ax.text(0.8, 1.85, notes, fontsize=10.5, va="top", bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fff7dc", "edgecolor": "#aa8f44"})
    ax.text(0.8, 0.65, "Static character vectors and candidate metadata are precomputed; TF-IDF/SVD never executes on the request path.", fontsize=10.5, style="italic")
    fig.tight_layout()
    fig.savefig(PRODUCTION_FIGURE_DIR / "architecture_diagram.png", dpi=160)
    plt.close(fig)


def save_package_metadata(frame: pd.DataFrame, versions: ServingVersions, sample_event: dict) -> None:
    ranking_config = RankingConfig(random_seed=RANDOM_SEED)
    (MODEL_DIR / "ranking_config.json").write_text(json.dumps(json_safe(asdict(ranking_config)), indent=2), encoding="utf-8")
    model = CatBoostClassifier()
    model.load_model(MODEL_DIR / "catboost_primary.cbm")
    builder = joblib.load(MODEL_DIR / "feature_builder_serving.pkl")
    sample, categorical = builder.transform(frame.head(1), "full")
    schema = {
        "feature_version": versions.feature_version,
        "feature_count": len(model.feature_names_),
        "ordered_features": model.feature_names_,
        "categorical_features": categorical,
        "dtypes": {column: str(sample[column].dtype) for column in sample},
        "online_text_transformation": False,
        "unknown_character_text_vector": "zeros unless precomputed at publication time",
    }
    (MODEL_DIR / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    model_files = [
        (MODEL_DIR / "catboost_primary.cbm", "online_worker"),
        (MODEL_DIR / "calibrator.pkl", "online_worker"),
        (MODEL_DIR / "feature_builder_serving.pkl", "online_worker"),
        (MODEL_DIR / "character_text_encoder.pkl", "publication_time_precompute"),
        (MODEL_DIR / "group_prior.pkl", "online_worker_fallback"),
        (MODEL_DIR / "global_prior.json", "online_worker_fallback"),
        (MODEL_DIR / "ranking_config.json", "online_worker"),
        (MODEL_DIR / "feature_schema.json", "online_worker"),
    ]
    manifest = {
        "versions": asdict(versions),
        "artifacts": [
            {
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "load_scope": load_scope,
            }
            for path, load_scope in model_files
        ],
        "online_worker_bytes": sum(path.stat().st_size for path, scope in model_files if scope.startswith("online_worker")),
        "serving_invariants": {
            "batch_candidate_inference": True,
            "probability_calibration": True,
            "online_text_transformation": False,
            "safety_missing_behavior": "fail_closed",
            "model_fallback": "hierarchical app_category/site_category/banner_pos CTR prior, then global CTR",
            "counter_fallback": "neutral pacing and fatigue",
        },
    }
    (MODEL_DIR / "serving_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (PRODUCTION_TABLE_DIR / "sample_decision_log.json").write_text(json.dumps(sample_event, indent=2), encoding="utf-8")

    pd.DataFrame([
        {"component": "Candidate retrieval", "p99_budget_ms": 8},
        {"component": "Eligibility filtering", "p99_budget_ms": 3},
        {"component": "Feature lookup and construction", "p99_budget_ms": 10},
        {"component": "Batch inference and calibration", "p99_budget_ms": 12},
        {"component": "Ranking adjustments and sorting", "p99_budget_ms": 4},
        {"component": "Request handling and network reserve", "p99_budget_ms": 13},
    ]).to_csv(PRODUCTION_TABLE_DIR / "latency_budget.csv", index=False)
    pd.DataFrame([
        {"asset": "character_features", "storage": "versioned in-memory cache", "precomputed": "safety, creator, created_at, text SVD, popularity bucket", "request_path_behavior": "lookup only"},
        {"asset": "candidate_features", "storage": "candidate store/cache", "precomputed": "C-fields, targeting, active state, safety, creative metadata", "request_path_behavior": "retrieve and validate"},
        {"asset": "online_state", "storage": "low-latency key-value store", "precomputed": "campaign spend, exposure counts, frequency caps", "request_path_behavior": "batched multi-get"},
        {"asset": "model_bundle", "storage": "worker memory", "precomputed": "CatBoost, calibrator, schema, priors, ranking config", "request_path_behavior": "batch inference"},
    ]).to_csv(PRODUCTION_TABLE_DIR / "cache_precompute_inventory.csv", index=False)
    pd.DataFrame([
        {"failure": "model unavailable", "behavior": "hierarchical group CTR prior", "safety_preserved": True},
        {"failure": "character metadata missing", "behavior": "unknown tokens and zero text vector; require safety tier", "safety_preserved": True},
        {"failure": "counter store unavailable", "behavior": "neutral pacing/fatigue; retain hard eligibility", "safety_preserved": True},
        {"failure": "all candidates filtered", "behavior": "house ad or no-ad response", "safety_preserved": True},
        {"failure": "safety feature missing", "behavior": "fail closed", "safety_preserved": True},
    ]).to_csv(PRODUCTION_TABLE_DIR / "fallback_matrix.csv", index=False)


def main() -> None:
    ensure_artifact_dirs()
    prepare_serving_feature_builder()
    frame = pd.read_parquet(PREPARED_PATH)
    catalog = load_character_catalog(DATASET_DIR / "characters.csv")
    versions = ServingVersions(MODEL_VERSION, FEATURE_VERSION, CALIBRATION_VERSION, RANKING_POLICY_VERSION)
    metrics, runs, sample_event = benchmark(frame, catalog, versions)
    metrics.to_csv(SHARED_METRIC_DIR / "inference_benchmark.csv", index=False)
    runs.to_csv(PRODUCTION_TABLE_DIR / "inference_benchmark_runs.csv", index=False)
    save_benchmark_figure(metrics)
    save_architecture_diagram()
    save_package_metadata(frame, versions, sample_event)
    print(metrics[["candidate_count", "median_latency_ms", "p95_latency_ms", "p99_latency_ms", "meets_p99_target"]].to_string(index=False))


if __name__ == "__main__":
    main()
