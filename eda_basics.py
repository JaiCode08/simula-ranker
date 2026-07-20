import argparse
import pandas as pd
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--impressions", default="dataset/impressions.csv")
    p.add_argument("--characters", default="dataset/characters.csv")
    p.add_argument("--nrows", type=int, default=None, help="cap rows for a fast first pass")
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 70)
    print("LOADING")
    print("=" * 70)
    imp = pd.read_csv(args.impressions, nrows=args.nrows, dtype={"id": str})
    chars = pd.read_csv(args.characters)

    print(f"impressions: {imp.shape[0]:,} rows, {imp.shape[1]} cols")
    print(f"characters:  {chars.shape[0]:,} rows, {chars.shape[1]} cols")
    print()
    print("impressions dtypes:")
    print(imp.dtypes)
    print()
    print("characters dtypes:")
    print(chars.dtypes)

    # ---- hour parsing ----
    print()
    print("=" * 70)
    print("TIME RANGE")
    print("=" * 70)
    imp["hour_dt"] = pd.to_datetime(imp["hour"], format="%y%m%d%H")
    print(f"min hour: {imp['hour_dt'].min()}")
    print(f"max hour: {imp['hour_dt'].max()}")
    print(f"span: {imp['hour_dt'].max() - imp['hour_dt'].min()}")
    print(f"distinct hour buckets: {imp['hour'].nunique()}")
    rows_per_day = imp.groupby(imp["hour_dt"].dt.date).size()
    print("\nrows per day:")
    print(rows_per_day)

    # ---- overall CTR ----
    print()
    print("=" * 70)
    print("CTR")
    print("=" * 70)
    overall_ctr = imp["click"].mean()
    print(f"overall CTR: {overall_ctr:.4%}")

    ctr_by_day = imp.groupby(imp["hour_dt"].dt.date)["click"].mean()
    print("\nCTR by day (watch for drift/novelty decay):")
    print(ctr_by_day)

    ctr_by_hod = imp.groupby(imp["hour_dt"].dt.hour)["click"].mean()
    print("\nCTR by hour-of-day:")
    print(ctr_by_hod)

    if "conversation_turn" in imp.columns:
        print("\nCTR by conversation_turn (bucketed):")
        turn_bucket = pd.cut(imp["conversation_turn"], bins=[0, 1, 2, 3, 5, 10, 20, 1000])
        print(imp.groupby(turn_bucket, observed=True)["click"].agg(["mean", "count"]))

    if "session_msg_count" in imp.columns:
        print("\nCTR by session_msg_count (bucketed):")
        smc_bucket = pd.cut(imp["session_msg_count"], bins=[0, 2, 5, 10, 20, 50, 100, 100000])
        print(imp.groupby(smc_bucket, observed=True)["click"].agg(["mean", "count"]))

    # ---- cardinality ----
    print()
    print("=" * 70)
    print("CARDINALITY (drives encoding / hashing strategy)")
    print("=" * 70)
    cat_cols = [c for c in imp.columns if c not in
                ("id", "click", "hour", "hour_dt", "conversation_turn", "session_msg_count")]
    card = imp[cat_cols].nunique().sort_values(ascending=False)
    print(card)

    # ---- character join coverage ----
    print()
    print("=" * 70)
    print("CHARACTER JOIN COVERAGE")
    print("=" * 70)
    if "character_id" in imp.columns:
        joinable = imp["character_id"].isin(chars["character_id"])
        print(f"impressions with character_id found in characters.csv: {joinable.mean():.4%}")
        print(f"distinct character_id in impressions: {imp['character_id'].nunique():,}")
        print(f"distinct character_id in characters.csv: {chars['character_id'].nunique():,}")
        # characters that appear in impressions but never in characters.csv -> data quality flag
        missing = imp.loc[~joinable, "character_id"].nunique()
        print(f"character_ids in impressions NOT in characters.csv: {missing:,}")

        # exposure skew - how concentrated is impression volume across characters?
        char_counts = imp["character_id"].value_counts()
        top10_share = char_counts.head(10).sum() / char_counts.sum()
        top1pct_n = max(1, len(char_counts) // 100)
        top1pct_share = char_counts.head(top1pct_n).sum() / char_counts.sum()
        print(f"\ntop 10 characters account for {top10_share:.2%} of impressions")
        print(f"top 1% of characters account for {top1pct_share:.2%} of impressions")
        print(f"characters with <=5 impressions total: {(char_counts <= 5).sum():,} "
              f"({(char_counts <= 5).sum() / len(char_counts):.2%} of all characters)")

    # ---- missing / null audit ----
    print()
    print("=" * 70)
    print("NULLS")
    print("=" * 70)
    print(imp.isnull().sum()[imp.isnull().sum() > 0])

    print()

if __name__ == "__main__":
    main()