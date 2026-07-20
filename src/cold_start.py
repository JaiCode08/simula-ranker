"""Leakage-safe cold-start flags and an interpretable character fallback."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ENTITY_COLUMNS = {
    "cold_character": "character_id",
    "cold_device_id": "device_id",
    "cold_device_ip": "device_ip",
    "cold_app": "app_id",
    "cold_site": "site_id",
}
HISTORY_LABELS = ["0", "1-20", "21-99", "100+"]


def character_history_bucket(counts: pd.Series) -> pd.Series:
    return pd.cut(
        counts,
        bins=[-1, 0, 20, 99, np.inf],
        labels=HISTORY_LABELS,
        ordered=True,
    ).astype("string")


@dataclass
class ColdStartProfiler:
    entity_counts: dict[str, pd.Series] = field(default_factory=dict)

    def fit(self, training: pd.DataFrame) -> "ColdStartProfiler":
        self.entity_counts = {
            column: training[column].value_counts(dropna=False)
            for column in ENTITY_COLUMNS.values()
        }
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.entity_counts:
            raise RuntimeError("ColdStartProfiler must be fit on historical rows first")
        flags = pd.DataFrame(index=frame.index)
        for flag, column in ENTITY_COLUMNS.items():
            counts = frame[column].map(self.entity_counts[column]).fillna(0).astype("int64")
            flags[flag] = counts.eq(0)
            flags[f"{column}_training_impressions"] = counts
        character_counts = flags["character_id_training_impressions"]
        flags["low_history_character"] = character_counts.between(1, 99)
        flags["character_history_bucket"] = character_history_bucket(character_counts)
        flags["character_graduated"] = character_counts.ge(100)
        return flags


@dataclass
class HierarchicalCharacterPrior:
    """Smoothed training-only fallback for characters with no impression history."""

    alpha: float = 50.0
    min_observations: int = 100
    global_ctr: float = 0.0
    levels: list[list[str]] = field(default_factory=lambda: [
        ["safety_tier"],
        ["safety_tier", "creator_type"],
        ["safety_tier", "creator_type", "app_category"],
    ])
    tables: list[pd.DataFrame] = field(default_factory=list)

    def fit(self, training: pd.DataFrame) -> "HierarchicalCharacterPrior":
        self.global_ctr = float(training["click"].mean())
        self.tables = []
        for columns in self.levels:
            grouped = training.groupby(columns, observed=True)["click"].agg(["sum", "count"])
            grouped["prior"] = (
                grouped["sum"] + self.alpha * self.global_ctr
            ) / (grouped["count"] + self.alpha)
            self.tables.append(grouped[["count", "prior"]])
        return self

    def predict(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not self.tables:
            raise RuntimeError("HierarchicalCharacterPrior must be fit first")
        prediction = np.full(len(frame), self.global_ctr, dtype=float)
        source = np.full(len(frame), "global_ctr", dtype=object)
        # Broad levels are applied first; more specific eligible cohorts override.
        for columns, table in zip(self.levels, self.tables):
            keys = frame[columns[0]] if len(columns) == 1 else pd.MultiIndex.from_frame(frame[columns])
            counts = table["count"].reindex(keys).to_numpy()
            priors = table["prior"].reindex(keys).to_numpy()
            usable = np.isfinite(counts) & (counts >= self.min_observations) & np.isfinite(priors)
            prediction[usable] = priors[usable]
            source[usable] = "×".join(columns)
        return prediction, source


@dataclass
class ColdStartHandler:
    profiler: ColdStartProfiler
    cohort_prior: HierarchicalCharacterPrior
    graduation_impressions: int = 100

    def route(
        self,
        frame: pd.DataFrame,
        primary_pctr: np.ndarray,
        metadata_text_pctr: np.ndarray | None = None,
    ) -> pd.DataFrame:
        flags = self.profiler.transform(frame)
        cohort_pctr, cohort_source = self.cohort_prior.predict(frame)
        primary_pctr = np.asarray(primary_pctr, dtype=float)
        if len(primary_pctr) != len(frame):
            raise ValueError("primary_pctr length must match frame")
        if metadata_text_pctr is None:
            metadata_text_pctr = cohort_pctr
            low_history_route = "pregraduation_cohort_prior"
        else:
            metadata_text_pctr = np.asarray(metadata_text_pctr, dtype=float)
            if len(metadata_text_pctr) != len(frame):
                raise ValueError("metadata_text_pctr length must match frame")
            low_history_route = "pregraduation_metadata_text"
        counts = flags["character_id_training_impressions"].to_numpy()
        cold = flags["cold_character"].to_numpy()
        graduated = counts >= self.graduation_impressions
        selected = np.where(cold, cohort_pctr, np.where(graduated, primary_pctr, metadata_text_pctr))
        route = np.where(
            cold,
            "cold_character_cohort_prior",
            np.where(graduated, "graduated_primary_model", low_history_route),
        )
        return pd.DataFrame({
            "character_training_impressions": flags["character_id_training_impressions"].to_numpy(),
            "character_history_bucket": flags["character_history_bucket"].to_numpy(),
            "character_graduated": graduated,
            "cohort_pctr": cohort_pctr,
            "cohort_source": cohort_source,
            "primary_pctr": primary_pctr,
            "metadata_text_pctr": metadata_text_pctr,
            "selected_pctr": selected,
            "route": route,
        }, index=frame.index)
