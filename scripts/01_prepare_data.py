from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd

from src.config import DATASET_DIR, FIGURE_DIR, METRIC_DIR, PREPARED_PATH, TABLE_DIR, ensure_artifact_dirs
from src.data import load_and_prepare, save_validation, time_splits


def main() -> None:
    ensure_artifact_dirs()
    frame, validation = load_and_prepare(DATASET_DIR / "impressions.csv", DATASET_DIR / "characters.csv")
    frame.to_parquet(PREPARED_PATH, index=False, compression="zstd")
    save_validation(frame, validation, TABLE_DIR / "data_validation.json", TABLE_DIR / "prepared_schema.csv")

    split_rows = []
    for split in time_splits():
        train = frame["hour_dt"] < split.train_end
        valid = frame["hour_dt"] >= split.validation_start
        if split.validation_end is not None:
            valid &= frame["hour_dt"] < split.validation_end
        split_rows.append({
            "name": split.name, "train_end_exclusive": split.train_end.isoformat(),
            "validation_start": split.validation_start.isoformat(),
            "validation_end_exclusive": split.validation_end.isoformat() if split.validation_end else None,
            "train_rows": int(train.sum()), "validation_rows": int(valid.sum()),
            "overlap_rows": int((train & valid).sum()),
        })
    (METRIC_DIR / "time_splits.json").write_text(json.dumps(split_rows, indent=2), encoding="utf-8")

    availability = [
        ("banner_pos, site_*, app_*, device_*, C*", "safe", "Candidate/context values available at impression time", "primary"),
        ("character_id, name, description, safety_tier, creator_type, created_at", "safe", "Character metadata available before scoring", "primary"),
        ("conversation_turn", "safe", "Current turn is known when the ad is rendered", "primary"),
        ("hour-derived features", "safe", "Serving timestamp is known", "primary"),
        ("session_msg_count", "caution", "May be final session length and unavailable at an earlier impression", "diagnostic_only"),
        ("num_interactions", "caution", "Snapshot time is unknown and may include future activity", "diagnostic_only"),
        ("target-derived CTR encodings", "caution", "Must be ordered or fit on past training rows only", "excluded"),
        ("frequency counts", "safe_with_control", "Fit on the historical training window only; unseen maps to zero", "primary"),
    ]
    pd.DataFrame(availability, columns=["feature", "availability", "reason", "usage"]).to_csv(TABLE_DIR / "feature_availability.csv", index=False)

    hourly = frame.set_index("hour_dt").resample("h").size()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(hourly.index, hourly.values, color="#35618f", linewidth=1.2)
    colors = ["#c44e52", "#55a868", "#8172b2", "#dd8452"]
    for split, color in zip(time_splits(), colors):
        ax.axvline(split.validation_start, color=color, linestyle="--", label=f"{split.name}: {split.validation_start:%b %d %H:%M}")
    ax.set(title="Hourly impression volume and expanding-window boundaries", xlabel="UTC hour (Oct 21–30, 2014; Oct 30 partial)", ylabel="Impressions")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIGURE_DIR / "split_timeline.png", dpi=160); plt.close(fig)

    categorical = [c for c in frame.columns if c.endswith("_id") or c in ["device_ip", "device_model", "site_domain", "site_category", "app_domain", "app_category", "C14", "C17"]]
    cardinality = frame[categorical].nunique().sort_values()
    fig, ax = plt.subplots(figsize=(9, 6)); cardinality.plot.barh(ax=ax, color="#4c72b0")
    ax.set(xlabel="Unique values (log scale)", title="Feature cardinality on 1,000,000 impressions"); ax.set_xscale("log")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "feature_cardinality.png", dpi=160); plt.close(fig)

    split = pd.Timestamp("2014-10-28 12:00", tz="UTC")
    train, valid = frame[frame.hour_dt < split], frame[frame.hour_dt >= split]
    entities = ["character_id", "device_id", "device_ip", "site_id", "app_id"]
    unseen = pd.DataFrame({"feature": entities, "missing_rate": [float(valid[x].isna().mean()) for x in entities], "unseen_rate": [float((~valid[x].isin(train[x])).mean()) for x in entities]})
    unseen.to_csv(TABLE_DIR / "feature_missing_unseen_rates.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5)); unseen.set_index("feature")[["missing_rate", "unseen_rate"]].plot.bar(ax=ax)
    ax.set(title="Missing and unseen rates in final chronological validation", ylabel="Share of validation rows", xlabel="Feature"); ax.legend(["Missing", "Unseen"])
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "feature_missing_unseen_rates.png", dpi=160); plt.close(fig)
    print(f"Prepared {len(frame):,} rows -> {PREPARED_PATH}")


if __name__ == "__main__":
    main()
