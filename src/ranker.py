"""Candidate eligibility, calibrated CTR scoring, and transparent ranking policy."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cmp_to_key
import hashlib
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .data import CHARACTER_DTYPES

CANDIDATE_FEATURES = [
    "banner_pos", "C1", "C14", "C15", "C16", "C17", "C18", "C19", "C20", "C21",
]
SHARED_SURFACE_FEATURES = [
    "site_id", "site_domain", "site_category", "app_id", "app_domain", "app_category",
    "device_id", "device_ip", "device_model", "device_type", "device_conn_type",
]
CHARACTER_FEATURES = [
    "character_id", "character_name", "character_description", "safety_tier", "creator_type", "created_at",
]
POLICY_INPUT_FIELDS = [
    "active", "campaign_active", "budget_exhausted", "budget_remaining", "targeting_match",
    "advertiser_blocked", "creative_size", "creative_size_valid", "actual_spend_fraction",
    "expected_time_fraction", "quality_multiplier", "user_campaign_impressions_24h",
    "user_creative_impressions_24h", "user_character_campaign_impressions_24h",
    "candidate_history_count", "policy_metadata_simulated",
]


class RankingInputError(ValueError):
    """Raised when a ranking request cannot be safely interpreted."""


class CTRScorer(Protocol):
    def score(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class RankingConfig:
    safety_matrix: dict[str, frozenset[str]] = field(default_factory=lambda: {
        "sfw": frozenset({"sfw"}),
        "suggestive": frozenset({"sfw", "suggestive"}),
        "mature": frozenset({"sfw", "suggestive", "mature"}),
    })
    valid_banner_positions: frozenset[int] = frozenset({0, 1, 2, 3, 4, 5, 7})
    pacing_bounds: tuple[float, float] = (0.7, 1.2)
    quality_bounds: tuple[float, float] = (0.8, 1.1)
    exploration_beta: float = 0.01
    exploration_cap: float = 0.02
    exploration_share: float = 0.10
    near_tie_threshold: float = 0.002
    random_seed: int = 42
    blocked_advertisers: frozenset[str] = frozenset()


class ArtifactCTRScorer:
    """Loads the shared Stage 1 feature pipeline, CatBoost model, and calibrator."""

    def __init__(self, feature_builder, model: CatBoostClassifier, calibrator) -> None:
        self.feature_builder = feature_builder
        self.model = model
        self.calibrator = calibrator

    @classmethod
    def load(cls, model_dir: Path, *, allow_online_text_encoding: bool = True) -> "ArtifactCTRScorer":
        serving_builder = model_dir / "feature_builder_serving.pkl"
        builder_path = serving_builder if not allow_online_text_encoding and serving_builder.is_file() else model_dir / "feature_builder.pkl"
        builder = joblib.load(builder_path)
        if not allow_online_text_encoding:
            # Known-character vectors are already materialized in the builder.
            # Truly unknown characters receive a zero text vector in serving;
            # TF-IDF/SVD is never run on the request path.
            builder.text_encoder = None
        calibrator = joblib.load(model_dir / "calibrator.pkl")
        model = CatBoostClassifier()
        model.load_model(model_dir / "catboost_primary.cbm")
        return cls(builder, model, calibrator)

    def score(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        features, _ = self.feature_builder.transform(frame, "full")
        if self.model.feature_names_ and self.model.feature_names_ != features.columns.tolist():
            raise RuntimeError("Saved model feature order does not match the feature builder")
        raw = np.asarray(self.model.predict_proba(features)[:, 1], dtype=float)
        calibrated = np.asarray(self.calibrator.predict(raw), dtype=float)
        return raw, calibrated


def load_character_catalog(path: Path) -> pd.DataFrame:
    catalog = pd.read_csv(path, dtype=CHARACTER_DTYPES)
    catalog["created_at"] = pd.to_datetime(catalog["created_at"], utc=True, errors="raise")
    return catalog.drop_duplicates("character_id").set_index("character_id", drop=False)


class CandidateRanker:
    """Ranks eligible candidates while keeping prediction and policy separate."""

    def __init__(
        self,
        scorer: CTRScorer,
        character_catalog: pd.DataFrame | None = None,
        config: RankingConfig | None = None,
    ) -> None:
        self.scorer = scorer
        self.config = config or RankingConfig()
        if character_catalog is not None and "character_id" in character_catalog:
            character_catalog = character_catalog.drop_duplicates("character_id").set_index("character_id", drop=False)
        self.character_catalog = character_catalog

    def rank(
        self,
        context: dict,
        candidates: list[dict],
        *,
        exploration_enabled: bool = False,
        request_id: str = "request",
        include_ineligible: bool = False,
    ) -> list[dict]:
        if not candidates:
            return []
        enriched = self._enrich_context(context)
        seen_ids: set[str] = set()
        eligible: list[tuple[dict, list[str]]] = []
        excluded: list[dict] = []

        for raw_candidate in candidates:
            candidate = dict(raw_candidate)
            candidate_id = str(candidate.get("candidate_id", "")).strip()
            if not candidate_id:
                raise RankingInputError("Every candidate requires a non-empty candidate_id")
            if candidate_id in seen_ids:
                raise RankingInputError(f"Duplicate candidate_id: {candidate_id}")
            seen_ids.add(candidate_id)
            reasons = self._eligibility_reasons(enriched, candidate)
            if reasons:
                excluded.append(self._excluded_result(candidate, reasons))
            else:
                eligible.append((candidate, reasons))

        ranked: list[dict] = []
        if eligible:
            scoring_frame = self._build_scoring_frame(enriched, [candidate for candidate, _ in eligible])
            raw_pctr, pctr = self.scorer.score(scoring_frame)
            self._validate_probabilities(raw_pctr, pctr, len(eligible))
            for index, (candidate, _) in enumerate(eligible):
                policy = self._apply_policy(
                    candidate,
                    float(pctr[index]),
                    exploration_enabled=exploration_enabled,
                    request_id=request_id,
                )
                result = {
                    "rank": None,
                    "candidate_id": str(candidate["candidate_id"]),
                    "campaign_id": candidate.get("campaign_id"),
                    "creative_id": candidate.get("creative_id"),
                    "advertiser_id": candidate.get("advertiser_id"),
                    "ad_safety_tier": str(candidate["ad_safety_tier"]).lower(),
                    "eligible": True,
                    **self._candidate_audit_fields(candidate),
                    "raw_pctr": float(raw_pctr[index]),
                    "pctr": float(pctr[index]),
                    **policy,
                }
                if enriched["_character_known"]:
                    result["reason_codes"].append("context:known_character")
                else:
                    result["reason_codes"].extend([
                        "context:unseen_character",
                        "context:frozen_text_and_metadata_features",
                    ])
                ranked.append(result)

            ranked.sort(key=cmp_to_key(self._compare))
            for rank, result in enumerate(ranked, 1):
                result["rank"] = rank
                result["reason_codes"].append("ranking:final_score_with_near_tie_policy")
            self._annotate_near_ties(ranked)

        return ranked + excluded if include_ineligible else ranked

    def _enrich_context(self, context: dict) -> dict:
        result: dict = {}
        character_id = str(context.get("character_id", "")).strip()
        if not character_id:
            raise RankingInputError("context.character_id is required")
        character_known = self.character_catalog is not None and character_id in self.character_catalog.index
        if character_known:
            row = self.character_catalog.loc[character_id]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            result.update(row.to_dict())
        result.update(context)
        result["character_id"] = character_id
        result["_character_known"] = character_known

        for column in ("character_name", "character_description"):
            if column not in result or pd.isna(result[column]):
                raise RankingInputError(f"Missing {column} for character {character_id}")
        for column in ("safety_tier", "creator_type", "created_at"):
            if column not in result or pd.isna(result[column]):
                raise RankingInputError(f"Missing {column} for character {character_id}")
        result["safety_tier"] = str(result["safety_tier"]).lower()
        if result["safety_tier"] not in self.config.safety_matrix:
            raise RankingInputError(f"Unknown character safety tier: {result['safety_tier']}")
        result["created_at"] = self._utc_timestamp(result["created_at"], "created_at")

        if "hour_dt" in result:
            result["hour_dt"] = self._utc_timestamp(result["hour_dt"], "hour_dt")
        elif "hour" in result:
            value = result["hour"]
            text = str(value)
            if text.isdigit() and len(text) == 8:
                result["hour_dt"] = pd.to_datetime(text, format="%y%m%d%H", utc=True, errors="raise")
            else:
                result["hour_dt"] = self._utc_timestamp(value, "hour")
        else:
            raise RankingInputError("context.hour or context.hour_dt is required")
        if result["hour_dt"] < result["created_at"]:
            raise RankingInputError("Character created_at is after the ranking opportunity")

        try:
            result["conversation_turn"] = max(1, int(result["conversation_turn"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise RankingInputError("context.conversation_turn must be a positive integer") from exc
        for column in SHARED_SURFACE_FEATURES:
            result.setdefault(column, "__missing__")
        return result

    @staticmethod
    def _utc_timestamp(value, name: str) -> pd.Timestamp:
        try:
            timestamp = pd.Timestamp(value)
        except Exception as exc:  # pandas raises several parse exception types
            raise RankingInputError(f"Could not parse {name}: {value}") from exc
        return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")

    def _eligibility_reasons(self, context: dict, candidate: dict) -> list[str]:
        reasons: list[str] = []
        if not bool(candidate.get("active", candidate.get("campaign_active", True))):
            reasons.append("ineligible:inactive_campaign")
        if bool(candidate.get("budget_exhausted", False)):
            reasons.append("ineligible:exhausted_budget")
        if candidate.get("budget_remaining") is not None and float(candidate["budget_remaining"]) <= 0:
            reasons.append("ineligible:exhausted_budget")
        if not bool(candidate.get("targeting_match", True)):
            reasons.append("ineligible:targeting_mismatch")

        ad_tier = str(candidate.get("ad_safety_tier", "")).lower()
        if not ad_tier or ad_tier not in {"sfw", "suggestive", "mature"}:
            reasons.append("ineligible:missing_or_invalid_ad_safety_tier")
        elif ad_tier not in self.config.safety_matrix[context["safety_tier"]]:
            reasons.append("ineligible:safety_incompatible")

        advertiser_id = str(candidate.get("advertiser_id", ""))
        blocked = bool(candidate.get("advertiser_blocked", False))
        blocked = blocked or advertiser_id in self.config.blocked_advertisers
        blocked = blocked or advertiser_id in {str(x) for x in context.get("blocked_advertisers", [])}
        if blocked:
            reasons.append("ineligible:blocked_advertiser")

        try:
            banner_pos = int(candidate["banner_pos"])
        except (KeyError, TypeError, ValueError):
            banner_pos = -1
        allowed = context.get("allowed_banner_positions", self.config.valid_banner_positions)
        if banner_pos not in self.config.valid_banner_positions or banner_pos not in set(allowed):
            reasons.append("ineligible:invalid_banner_position")
        if not bool(candidate.get("creative_size_valid", True)):
            reasons.append("ineligible:invalid_creative_size")
        if context.get("allowed_creative_sizes") is not None:
            if candidate.get("creative_size") not in set(context["allowed_creative_sizes"]):
                reasons.append("ineligible:invalid_creative_size")
        return list(dict.fromkeys(reasons))

    @staticmethod
    def _candidate_audit_fields(candidate: dict) -> dict:
        result = {column: candidate.get(column) for column in CANDIDATE_FEATURES}
        for column in POLICY_INPUT_FIELDS:
            output_name = "requested_quality_multiplier" if column == "quality_multiplier" else column
            result[output_name] = candidate.get(column)
        return result

    @classmethod
    def _excluded_result(cls, candidate: dict, reasons: list[str]) -> dict:
        return {
            "rank": None,
            "candidate_id": str(candidate["candidate_id"]),
            "campaign_id": candidate.get("campaign_id"),
            "creative_id": candidate.get("creative_id"),
            "advertiser_id": candidate.get("advertiser_id"),
            "ad_safety_tier": candidate.get("ad_safety_tier"),
            "eligible": False,
            **cls._candidate_audit_fields(candidate),
            "raw_pctr": None,
            "pctr": None,
            "pacing_multiplier": None,
            "fatigue_multiplier": None,
            "quality_multiplier": None,
            "exploration_bonus": None,
            "uncertainty_adjusted_estimate": None,
            "policy_adjustment": None,
            "final_score": None,
            "recent_fatigue_count": None,
            "total_exposure_count": None,
            "pacing_health": None,
            "reason_codes": reasons,
        }

    @staticmethod
    def _validate_probabilities(raw: np.ndarray, calibrated: np.ndarray, expected: int) -> None:
        if len(raw) != expected or len(calibrated) != expected:
            raise RuntimeError("CTR scorer returned the wrong number of predictions")
        if not np.isfinite(raw).all() or not np.isfinite(calibrated).all():
            raise RuntimeError("CTR scorer returned non-finite probabilities")
        if ((raw < 0) | (raw > 1)).any() or ((calibrated < 0) | (calibrated > 1)).any():
            raise RuntimeError("CTR scorer returned probabilities outside [0, 1]")

    def _build_scoring_frame(self, context: dict, candidates: list[dict]) -> pd.DataFrame:
        rows = []
        for candidate in candidates:
            row = {column: context.get(column, "__missing__") for column in SHARED_SURFACE_FEATURES}
            row.update({column: context[column] for column in CHARACTER_FEATURES})
            row["hour_dt"] = context["hour_dt"]
            row["conversation_turn"] = context["conversation_turn"]
            for column in CANDIDATE_FEATURES:
                row[column] = candidate.get(column, "__missing__")
            rows.append(row)
        return pd.DataFrame(rows)

    def _apply_policy(
        self,
        candidate: dict,
        pctr: float,
        *,
        exploration_enabled: bool,
        request_id: str,
    ) -> dict:
        reasons = ["score:calibrated_pctr"]
        if candidate.get("policy_metadata_simulated", False):
            reasons.append("policy:simulated_metadata")

        actual = candidate.get("actual_spend_fraction")
        expected = candidate.get("expected_time_fraction")
        if actual is None or expected is None:
            pacing = 1.0
            pacing_health = 1.0
            reasons.append("pacing:default_1.0_simulated_interface")
        else:
            actual_value = float(np.clip(float(actual), 0, 1))
            expected_value = float(np.clip(float(expected), 0, 1))
            raw_pacing = expected_value / max(actual_value, 1e-6)
            pacing = float(np.clip(raw_pacing, *self.config.pacing_bounds))
            pacing_health = float(1 - abs(expected_value - actual_value))
            reasons.append(f"pacing:bounded_{pacing:.3f}")

        exposure_fields = [
            "user_campaign_impressions_24h",
            "user_creative_impressions_24h",
            "user_character_campaign_impressions_24h",
        ]
        exposure_metadata_present = any(name in candidate for name in exposure_fields)
        exposures = [max(0, int(candidate.get(name, 0))) for name in exposure_fields]
        recent_fatigue = max(exposures)
        total_exposure = sum(exposures)
        fatigue = {0: 1.0, 1: 0.95, 2: 0.85, 3: 0.70}.get(recent_fatigue, 0.50)
        if exposure_metadata_present:
            reasons.append(f"fatigue:{recent_fatigue}_exposures_multiplier_{fatigue:.2f}")
        else:
            reasons.append("fatigue:default_1.0_simulated_interface")

        raw_quality = float(candidate.get("quality_multiplier", 1.0))
        quality = float(np.clip(raw_quality, *self.config.quality_bounds))
        reasons.append(f"quality:bounded_{quality:.3f}" if raw_quality != 1 else "quality:default_1.0_simulated_interface")

        history_count = max(0, int(candidate.get("candidate_history_count", 0)))
        uncertainty_bonus = min(self.config.exploration_cap, self.config.exploration_beta / np.sqrt(history_count + 1))
        exploration_bonus = 0.0
        if exploration_enabled and self._in_exploration_share(request_id, str(candidate["candidate_id"])):
            exploration_bonus = float(uncertainty_bonus)
            reasons.append(f"exploration:deterministic_share_bonus_{exploration_bonus:.4f}")
        elif exploration_enabled:
            reasons.append("exploration:not_selected_for_share")
        else:
            reasons.append("exploration:disabled")

        final_score = pctr * pacing * fatigue * quality + exploration_bonus
        if not np.isfinite(final_score):
            raise RuntimeError("Policy produced a non-finite score")
        return {
            "pacing_multiplier": pacing,
            "fatigue_multiplier": fatigue,
            "quality_multiplier": quality,
            "exploration_bonus": exploration_bonus,
            "uncertainty_adjusted_estimate": float(pctr + uncertainty_bonus),
            "policy_adjustment": float(final_score - pctr),
            "final_score": float(final_score),
            "recent_fatigue_count": recent_fatigue,
            "total_exposure_count": total_exposure,
            "pacing_health": pacing_health,
            "reason_codes": reasons,
        }

    def _in_exploration_share(self, request_id: str, candidate_id: str) -> bool:
        text = f"{self.config.random_seed}|{request_id}|{candidate_id}".encode("utf-8")
        bucket = int.from_bytes(hashlib.sha256(text).digest()[:8], "big") / 2**64
        return bucket < self.config.exploration_share

    def _compare(self, left: dict, right: dict) -> int:
        score_difference = left["final_score"] - right["final_score"]
        if abs(score_difference) >= self.config.near_tie_threshold:
            return -1 if score_difference > 0 else 1
        comparison = self._tie_criterion(left, right)
        if comparison is not None:
            _, left_wins = comparison
            return -1 if left_wins else 1
        return -1 if left["candidate_id"] < right["candidate_id"] else (1 if left["candidate_id"] > right["candidate_id"] else 0)

    @staticmethod
    def _tie_criterion(left: dict, right: dict) -> tuple[str, bool] | None:
        criteria = [
            ("lower_recent_fatigue", left["recent_fatigue_count"], right["recent_fatigue_count"], False),
            ("healthier_budget_pacing", left["pacing_health"], right["pacing_health"], True),
            ("lower_total_exposure", left["total_exposure_count"], right["total_exposure_count"], False),
            ("higher_uncertainty_adjusted_estimate", left["uncertainty_adjusted_estimate"], right["uncertainty_adjusted_estimate"], True),
        ]
        for name, left_value, right_value, higher_wins in criteria:
            if not np.isclose(left_value, right_value):
                return name, left_value > right_value if higher_wins else left_value < right_value
        return None

    def _annotate_near_ties(self, ranked: list[dict]) -> None:
        for index in range(len(ranked) - 1):
            winner, loser = ranked[index], ranked[index + 1]
            if abs(winner["final_score"] - loser["final_score"]) >= self.config.near_tie_threshold:
                continue
            criterion = self._tie_criterion(winner, loser)
            reason = criterion[0] if criterion is not None else "deterministic_candidate_id"
            winner["reason_codes"].append(f"near_tie:won_by_{reason}")
            loser["reason_codes"].append(f"near_tie:lost_by_{reason}")
