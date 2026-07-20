"""Generate the three required synthetic candidate-ranking demonstrations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DATASET_DIR,
    MODEL_DIR,
    PREPARED_PATH,
    RANKING_FIGURE_DIR,
    RANKING_TABLE_DIR,
    ensure_artifact_dirs,
)
from src.ranker import (
    ArtifactCTRScorer,
    CANDIDATE_FEATURES,
    CandidateRanker,
    RankingConfig,
    SHARED_SURFACE_FEATURES,
    load_character_catalog,
)


def json_default(value):
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def context_from_row(row: pd.Series) -> dict:
    result = {column: row[column] for column in SHARED_SURFACE_FEATURES}
    result.update({
        "character_id": row["character_id"],
        "conversation_turn": int(row["conversation_turn"]),
        "hour_dt": row["hour_dt"],
        "allowed_banner_positions": [0, 1, 2, 3, 4, 5, 7],
    })
    return result


def candidate_bundles(frame: pd.DataFrame, example_number: int) -> list[dict]:
    sampled = frame.sample(n=min(10_000, len(frame)), random_state=100 + example_number)
    bundles = sampled.drop_duplicates(CANDIDATE_FEATURES).head(10)
    if len(bundles) < 10:
        raise RuntimeError("Could not obtain 10 distinct candidate feature bundles")
    candidates = []
    history_counts = [0, 1, 5, 20, 100, 2, 10, 50, 250, 500]
    for index, (_, row) in enumerate(bundles.iterrows()):
        item = {column: row[column] for column in CANDIDATE_FEATURES}
        item.update({
            "candidate_id": f"example_{example_number}_candidate_{index + 1:02d}",
            "campaign_id": f"campaign_{(index % 5) + 1:02d}",
            "creative_id": f"creative_{example_number}_{index + 1:02d}",
            "advertiser_id": f"advertiser_{(index % 4) + 1:02d}",
            "ad_safety_tier": "sfw" if index not in {5, 6} else ("suggestive" if index == 5 else "mature"),
            "active": index != 0,
            "budget_exhausted": index == 1,
            "targeting_match": index != 2,
            "advertiser_blocked": index == 3,
            "creative_size_valid": index != 4,
            "actual_spend_fraction": round(0.22 + 0.07 * index, 2),
            "expected_time_fraction": 0.55,
            "quality_multiplier": round(0.86 + 0.025 * (index % 8), 3),
            "user_campaign_impressions_24h": index % 5,
            "user_creative_impressions_24h": (index + 1) % 4,
            "user_character_campaign_impressions_24h": index % 3,
            "candidate_history_count": history_counts[index],
            "policy_metadata_simulated": True,
        })
        candidates.append(item)
    return candidates


def save_ranking_table(results: list[dict], path: Path) -> pd.DataFrame:
    table = pd.DataFrame(results)
    table["reason_codes"] = table["reason_codes"].map(lambda values: " | ".join(values))
    table.to_csv(path, index=False)
    return table


def save_ranking_figure(table: pd.DataFrame, title: str, path: Path) -> None:
    display = table.copy()
    display["label"] = display.apply(
        lambda row: f"#{int(row['rank'])} {row['candidate_id']}" if pd.notna(row["rank"]) else f"X {row['candidate_id']}",
        axis=1,
    )
    display = pd.concat([
        display[display["eligible"]].sort_values("rank", ascending=False),
        display[~display["eligible"]],
    ])
    y = np.arange(len(display))
    pctr = display["pctr"].fillna(0).to_numpy(float)
    adjustment = display["policy_adjustment"].fillna(0).to_numpy(float)
    final = display["final_score"].fillna(0).to_numpy(float)
    height = 0.23
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.barh(y - height, pctr, height=height, label="Calibrated pCTR", color="#4c72b0")
    ax.barh(y, adjustment, height=height, label="Policy adjustment", color="#dd8452")
    ax.barh(y + height, final, height=height, label="Final score", color="#55a868")
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_yticks(y, display["label"])
    ax.set(title=title, xlabel="Score (policy adjustment = final score − pCTR)", ylabel="Candidate")
    ax.legend(loc="best")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ensure_artifact_dirs()
    columns = list(dict.fromkeys([
        "impression_row_id", "hour_dt", "conversation_turn", "character_id", "safety_tier", "creator_type",
        *SHARED_SURFACE_FEATURES, *CANDIDATE_FEATURES,
    ]))
    frame = pd.read_parquet(PREPARED_PATH, columns=columns)
    catalog = load_character_catalog(DATASET_DIR / "characters.csv")
    scorer = ArtifactCTRScorer.load(MODEL_DIR)
    config = RankingConfig(exploration_share=0.10)
    ranker = CandidateRanker(scorer, character_catalog=catalog, config=config)

    first = frame[(frame["safety_tier"] == "sfw") & (frame["creator_type"] == "official") & (frame["conversation_turn"] <= 3)].iloc[0]
    second = frame[(frame["safety_tier"] == "mature") & (frame["creator_type"] == "community") & (frame["conversation_turn"] >= 11)].iloc[0]
    third_surface = frame.iloc[-1]
    contexts = [
        context_from_row(first),
        context_from_row(second),
        {
            **context_from_row(third_surface),
            "character_id": "unseen_demo_astral_cartographer",
            "character_name": "Astral Cartographer",
            "character_description": "Maps dream worlds and guides travelers through unfamiliar stars",
            "safety_tier": "suggestive",
            "creator_type": "community",
            "created_at": third_surface["hour_dt"] - pd.Timedelta(hours=12),
            "conversation_turn": 4,
        },
    ]
    titles = [
        "Example 1: SFW official character, early turn",
        "Example 2: Mature community character, late turn",
        "Example 3: Unseen character scored with frozen text and metadata",
    ]
    context_records = []
    for number, (ranking_context, title) in enumerate(zip(contexts, titles), 1):
        candidates = candidate_bundles(frame, number)
        results = ranker.rank(
            ranking_context,
            candidates,
            exploration_enabled=True,
            request_id=f"ranking_example_{number}",
            include_ineligible=True,
        )
        table = save_ranking_table(results, RANKING_TABLE_DIR / f"example_ranking_{number}.csv")
        save_ranking_figure(table, title, RANKING_FIGURE_DIR / f"example_ranking_{number}.png")
        context_records.append({
            "example": number,
            "title": title,
            "context": {
                key: (value.isoformat() if isinstance(value, pd.Timestamp) else value)
                for key, value in ranking_context.items()
            },
            "candidate_count": len(candidates),
            "eligible_count": int(table["eligible"].sum()),
            "excluded_count": int((~table["eligible"]).sum()),
            "explored_count": int((table["exploration_bonus"].fillna(0) > 0).sum()),
            "winner": table.loc[table["rank"] == 1, "candidate_id"].iloc[0],
        })
    (RANKING_TABLE_DIR / "example_contexts.json").write_text(
        json.dumps(context_records, indent=2, default=json_default), encoding="utf-8"
    )
    print(pd.DataFrame(context_records)[["example", "candidate_count", "eligible_count", "excluded_count", "explored_count", "winner"]].to_string(index=False))


if __name__ == "__main__":
    main()
