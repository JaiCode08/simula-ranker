"""Executable production-serving sketch with explicit caches and fallbacks."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Protocol

import joblib
import numpy as np
import pandas as pd

from .ranker import ArtifactCTRScorer, CandidateRanker, RankingConfig, RankingInputError


DYNAMIC_COUNTER_FIELDS = (
    "actual_spend_fraction",
    "expected_time_fraction",
    "user_campaign_impressions_24h",
    "user_creative_impressions_24h",
    "user_character_campaign_impressions_24h",
)
ONLINE_STATE_FIELDS = frozenset({
    *DYNAMIC_COUNTER_FIELDS,
    "budget_exhausted",
    "budget_remaining",
})


class CounterStoreUnavailable(RuntimeError):
    """Raised when serving must continue without online counters."""


class CandidateStore(Protocol):
    def retrieve(self, context: dict) -> list[dict]: ...


class CounterStore(Protocol):
    def get_many(self, candidate_ids: list[str]) -> dict[str, dict]: ...


class DecisionLogger(Protocol):
    def log(self, event: dict) -> None: ...


@dataclass(frozen=True)
class ServingVersions:
    model_version: str
    feature_version: str
    calibration_version: str
    ranking_policy_version: str


@dataclass(frozen=True)
class ServingConfig:
    house_ad_id: str | None = None
    fallback_on_model_error: bool = True


class InMemoryCandidateStore:
    """Demo stand-in for a retrieved, statically cached candidate set."""

    def __init__(self, candidates: list[dict]) -> None:
        self._candidates = [dict(candidate) for candidate in candidates]

    def retrieve(self, context: dict) -> list[dict]:
        return [dict(candidate) for candidate in self._candidates]


class InMemoryCounterStore:
    """Demo stand-in for campaign spend, exposure, and frequency-cap state."""

    def __init__(self, state: dict[str, dict] | None = None, *, available: bool = True) -> None:
        self.state = state or {}
        self.available = available

    def get_many(self, candidate_ids: list[str]) -> dict[str, dict]:
        if not self.available:
            raise CounterStoreUnavailable("counter store unavailable")
        return {candidate_id: dict(self.state.get(candidate_id, {})) for candidate_id in candidate_ids}


class InMemoryDecisionLogger:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def log(self, event: dict) -> None:
        self.events.append(event)


class JsonlDecisionLogger:
    """Synchronous demo logger; production would enqueue asynchronously."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, default=_json_default, separators=(",", ":")) + "\n")


class GroupPriorCTRScorer:
    """Interpretable app/site/banner fallback loaded from shared artifacts."""

    def __init__(self, prior) -> None:
        self.prior = prior

    @classmethod
    def load(cls, model_dir: Path) -> "GroupPriorCTRScorer":
        return cls(joblib.load(model_dir / "group_prior.pkl"))

    def score(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        probabilities = np.asarray(self.prior.predict(frame), dtype=float)
        return probabilities, probabilities


class ProductionRankingService:
    """Coordinates retrieval, online state, ranking, fallback, and audit logging."""

    def __init__(
        self,
        *,
        primary_ranker: CandidateRanker | None,
        fallback_ranker: CandidateRanker,
        candidate_store: CandidateStore,
        counter_store: CounterStore | None,
        logger: DecisionLogger,
        versions: ServingVersions,
        config: ServingConfig | None = None,
    ) -> None:
        self.primary_ranker = primary_ranker
        self.fallback_ranker = fallback_ranker
        self.candidate_store = candidate_store
        self.counter_store = counter_store
        self.logger = logger
        self.versions = versions
        self.config = config or ServingConfig()

    def serve(self, context: dict, *, request_id: str, exploration_enabled: bool = False) -> dict:
        started = time.perf_counter_ns()
        if not str(request_id).strip():
            raise RankingInputError("request_id is required")
        normalized_context = dict(context)
        normalized_context["hour_dt"] = _request_timestamp(normalized_context)
        normalized_context = self._unknown_character_defaults(normalized_context)

        retrieval_started = time.perf_counter_ns()
        candidates = self.candidate_store.retrieve(normalized_context)
        retrieval_ms = _elapsed_ms(retrieval_started)

        counter_started = time.perf_counter_ns()
        candidates, counter_status = self._attach_online_state(candidates)
        counter_ms = _elapsed_ms(counter_started)

        rank_started = time.perf_counter_ns()
        results, model_mode = self._rank(
            normalized_context,
            candidates,
            request_id=request_id,
            exploration_enabled=exploration_enabled,
        )
        ranking_ms = _elapsed_ms(rank_started)
        eligible = [row for row in results if row["eligible"]]
        chosen = min(eligible, key=lambda row: int(row["rank"])) if eligible else None
        status = "ok"
        if chosen is None:
            if self.config.house_ad_id:
                status = "house_ad"
                chosen = {
                    "candidate_id": self.config.house_ad_id,
                    "rank": 1,
                    "pctr": None,
                    "final_score": None,
                    "reason_codes": ["fallback:all_candidates_filtered_house_ad"],
                }
            else:
                status = "no_ad"

        event = {
            "request_id": str(request_id),
            "timestamp_utc": normalized_context["hour_dt"].isoformat(),
            "context": _json_safe(normalized_context),
            "retrieved_candidate_count": len(candidates),
            "candidate_decisions": _json_safe(results),
            "chosen_candidate_id": None if chosen is None else chosen["candidate_id"],
            "selection_propensity": 1.0,
            "propensity_semantics": "deterministic_conditional_on_request_and_policy_version",
            "status": status,
            "model_mode": model_mode,
            "counter_store_status": counter_status,
            "exploration_enabled": bool(exploration_enabled),
            "versions": asdict(self.versions),
        }
        self.logger.log(event)
        total_ms = _elapsed_ms(started)
        return {
            "request_id": str(request_id),
            "status": status,
            "chosen": chosen,
            "retrieved_candidate_count": len(candidates),
            "eligible_candidate_count": len(eligible),
            "model_mode": model_mode,
            "counter_store_status": counter_status,
            "versions": asdict(self.versions),
            "latency_ms": {
                "candidate_retrieval": retrieval_ms,
                "counter_lookup": counter_ms,
                "ranking": ranking_ms,
                "total": total_ms,
            },
        }

    def _rank(
        self,
        context: dict,
        candidates: list[dict],
        *,
        request_id: str,
        exploration_enabled: bool,
    ) -> tuple[list[dict], str]:
        if self.primary_ranker is not None:
            try:
                return self.primary_ranker.rank(
                    context,
                    candidates,
                    exploration_enabled=exploration_enabled,
                    request_id=request_id,
                    include_ineligible=True,
                ), "primary_catboost"
            except RuntimeError:
                if not self.config.fallback_on_model_error:
                    raise
        results = self.fallback_ranker.rank(
            context,
            candidates,
            exploration_enabled=False,
            request_id=request_id,
            include_ineligible=True,
        )
        for row in results:
            if row["eligible"]:
                row["reason_codes"].append("fallback:model_unavailable_hierarchical_group_prior")
        return results, "hierarchical_group_prior_fallback"

    def _unknown_character_defaults(self, context: dict) -> dict:
        result = dict(context)
        catalog = None
        if self.primary_ranker is not None:
            catalog = self.primary_ranker.character_catalog
        if catalog is None:
            catalog = self.fallback_ranker.character_catalog
        character_id = str(result.get("character_id", "")).strip()
        known = catalog is not None and character_id in catalog.index
        row = catalog.loc[character_id] if known else None
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        # Known-character safety comes only from the authoritative cache;
        # request data cannot downgrade or override it.
        safety = row.get("safety_tier") if known else result.get("safety_tier")
        if safety is None or pd.isna(safety) or str(safety).lower() not in {"sfw", "suggestive", "mature"}:
            raise RankingInputError("Character safety_tier is missing or invalid; safety fails closed")
        result["safety_tier"] = str(safety).lower()
        fallback_used = not known
        defaults = {
            "character_name": "__unknown_character__",
            "character_description": "",
            "creator_type": "unknown",
            "created_at": result["hour_dt"],
        }
        for field, default in defaults.items():
            cached = row.get(field) if known else result.get(field)
            if cached is None or pd.isna(cached):
                result[field] = default
                fallback_used = True
            elif not known:
                result[field] = cached
        if fallback_used:
            result["unknown_character_fallback"] = True
        return result

    def _attach_online_state(self, candidates: list[dict]) -> tuple[list[dict], str]:
        prepared = []
        for raw in candidates:
            candidate = dict(raw)
            for field in DYNAMIC_COUNTER_FIELDS:
                candidate.pop(field, None)
            prepared.append(candidate)
        if self.counter_store is None:
            return prepared, "unavailable_neutral_pacing_and_fatigue"
        try:
            state = self.counter_store.get_many([str(candidate.get("candidate_id", "")) for candidate in prepared])
        except CounterStoreUnavailable:
            return prepared, "unavailable_neutral_pacing_and_fatigue"
        for candidate in prepared:
            online = state.get(str(candidate.get("candidate_id", "")), {})
            candidate.update({field: value for field, value in online.items() if field in ONLINE_STATE_FIELDS})
        return prepared, "available"


def build_service_from_artifacts(
    *,
    model_dir: Path,
    character_catalog: pd.DataFrame,
    candidate_store: CandidateStore,
    counter_store: CounterStore | None,
    logger: DecisionLogger,
    versions: ServingVersions,
    ranking_config: RankingConfig | None = None,
    serving_config: ServingConfig | None = None,
) -> ProductionRankingService:
    primary_scorer = ArtifactCTRScorer.load(model_dir, allow_online_text_encoding=False)
    fallback_scorer = GroupPriorCTRScorer.load(model_dir)
    primary = CandidateRanker(primary_scorer, character_catalog, ranking_config)
    fallback = CandidateRanker(fallback_scorer, character_catalog, ranking_config)
    return ProductionRankingService(
        primary_ranker=primary,
        fallback_ranker=fallback,
        candidate_store=candidate_store,
        counter_store=counter_store,
        logger=logger,
        versions=versions,
        config=serving_config,
    )


def _elapsed_ms(started_ns: int) -> float:
    return (time.perf_counter_ns() - started_ns) / 1_000_000


def _request_timestamp(context: dict) -> pd.Timestamp:
    if "hour_dt" in context:
        timestamp = pd.Timestamp(context["hour_dt"])
    elif "hour" in context:
        text = str(context["hour"])
        timestamp = pd.to_datetime(text, format="%y%m%d%H", utc=True, errors="raise") if text.isdigit() and len(text) == 8 else pd.Timestamp(context["hour"])
    else:
        raise RankingInputError("context.hour or context.hour_dt is required")
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _json_default(value):
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return str(value)


def _json_safe(value):
    return json.loads(json.dumps(value, default=_json_default))
