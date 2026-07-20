"""Data loading, validation, and chronological split definitions."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import CALIBRATION_SPLIT, FINAL_SPLIT

IMPRESSION_DTYPES = {
    "id": "string", "hour": "int32", "click": "int8", "banner_pos": "int8",
    "site_id": "string", "site_domain": "string", "site_category": "string",
    "app_id": "string", "app_domain": "string", "app_category": "string",
    "device_id": "string", "device_ip": "string", "device_model": "string",
    "device_type": "int8", "device_conn_type": "int8", "C1": "int16",
    "C14": "int32", "C15": "int16", "C16": "int16", "C17": "int16",
    "C18": "int8", "C19": "int16", "C20": "int32", "C21": "int16",
    "character_id": "string", "conversation_turn": "int32", "session_msg_count": "int32",
}
CHARACTER_DTYPES = {
    "character_id": "string", "character_name": "string",
    "character_description": "string", "safety_tier": "string",
    "creator_type": "string", "num_interactions": "int64", "created_at": "string",
}


@dataclass(frozen=True)
class TimeSplit:
    name: str
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp | None


def time_splits() -> list[TimeSplit]:
    utc = "UTC"
    return [
        TimeSplit("fold_1", pd.Timestamp("2014-10-26", tz=utc), pd.Timestamp("2014-10-26", tz=utc), pd.Timestamp("2014-10-27", tz=utc)),
        TimeSplit("fold_2", pd.Timestamp("2014-10-27", tz=utc), pd.Timestamp("2014-10-27", tz=utc), pd.Timestamp("2014-10-28", tz=utc)),
        TimeSplit("fold_3", pd.Timestamp("2014-10-27 12:00", tz=utc), pd.Timestamp("2014-10-27 12:00", tz=utc), pd.Timestamp("2014-10-28 12:00", tz=utc)),
        TimeSplit("final", pd.Timestamp(FINAL_SPLIT), pd.Timestamp(FINAL_SPLIT), None),
    ]


def load_and_prepare(impressions_path: Path, characters_path: Path) -> tuple[pd.DataFrame, dict]:
    impressions = pd.read_csv(impressions_path, dtype=IMPRESSION_DTYPES)
    characters = pd.read_csv(characters_path, dtype=CHARACTER_DTYPES)
    raw_rows = len(impressions)
    assert raw_rows == 1_000_000, f"Expected 1,000,000 impressions, got {raw_rows:,}"
    # The supplied source violates the stated unique-ID contract. Preserve all
    # million impressions and add a deterministic row key; report the violation.
    source_id_unique = bool(impressions["id"].is_unique)
    duplicate_id_rows = int(impressions["id"].duplicated(keep=False).sum())
    impressions.insert(0, "impression_row_id", pd.RangeIndex(raw_rows, dtype="int64"))
    assert impressions["impression_row_id"].is_unique
    assert set(impressions["click"].unique()).issubset({0, 1}), "click must contain only 0/1"
    assert characters["character_id"].is_unique, "Character IDs are not unique"

    impressions["hour_dt"] = pd.to_datetime(
        impressions["hour"].astype("string"), format="%y%m%d%H", utc=True, errors="raise"
    )
    characters["created_at"] = pd.to_datetime(characters["created_at"], utc=True, errors="raise")
    frame = impressions.merge(characters, on="character_id", how="left", validate="many_to_one", indicator=True)
    assert (frame["_merge"] == "both").all(), "Some character IDs failed to join"
    frame = frame.drop(columns="_merge")
    assert len(frame) == raw_rows, "Join changed impression row count"
    assert frame["hour_dt"].notna().all() and frame["created_at"].notna().all()
    age_hours = (frame["hour_dt"] - frame["created_at"]).dt.total_seconds() / 3600
    assert (age_hours >= 0).all(), "Character age is negative"

    validation = {
        "impression_rows": raw_rows,
        "character_rows": len(characters),
        "joined_rows": len(frame),
        "unique_impression_ids": int(frame["id"].nunique()),
        "source_id_unique": source_id_unique,
        "duplicate_source_id_rows": duplicate_id_rows,
        "internal_impression_row_id_unique": bool(frame["impression_row_id"].is_unique),
        "unique_characters_in_impressions": int(frame["character_id"].nunique()),
        "unmatched_character_rows": 0,
        "date_min_utc": frame["hour_dt"].min().isoformat(),
        "date_max_utc": frame["hour_dt"].max().isoformat(),
        "target_rate": float(frame["click"].mean()),
        "target_values": sorted(int(x) for x in frame["click"].unique()),
        "null_cells": int(frame.isna().sum().sum()),
        "schema": {name: str(dtype) for name, dtype in frame.dtypes.items()},
    }
    return frame, validation


def save_validation(frame: pd.DataFrame, validation: dict, json_path: Path, schema_path: Path) -> None:
    json_path.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    pd.DataFrame({
        "column": frame.columns,
        "dtype": [str(x) for x in frame.dtypes],
        "non_null": [int(frame[c].notna().sum()) for c in frame],
        "unique": [int(frame[c].nunique(dropna=False)) for c in frame],
    }).to_csv(schema_path, index=False)


def split_masks(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    calibration_start = pd.Timestamp(CALIBRATION_SPLIT)
    validation_start = pd.Timestamp(FINAL_SPLIT)
    fit = frame["hour_dt"] < calibration_start
    calibration = (frame["hour_dt"] >= calibration_start) & (frame["hour_dt"] < validation_start)
    validation = frame["hour_dt"] >= validation_start
    assert not (fit & calibration).any() and not (fit & validation).any() and not (calibration & validation).any()
    return fit, calibration, validation


def read_prepared(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns)
