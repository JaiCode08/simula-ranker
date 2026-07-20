import argparse
import pandas as pd
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--impressions", default="dataset/impressions.csv")
    p.add_argument("--characters", default="dataset/characters.csv")
    p.add_argument("--nrows", type=int, default=None)
    p.add_argument("--split-frac", type=float, default=0.8,
                    help="fraction of TIME range used as 'train' for cold-start proxy")
    return p.parse_args()


def main():
    args = parse_args()
    imp = pd.read_csv(args.impressions, nrows=args.nrows, dtype={"id": str})
    chars = pd.read_csv(args.characters)
    imp["hour_dt"] = pd.to_datetime(imp["hour"], format="%y%m%d%H")
    imp = imp.sort_values("hour_dt").reset_index(drop=True)

    # ---- time-based split point ----
    split_idx = int(len(imp) * args.split_frac)
    split_time = imp.iloc[split_idx]["hour_dt"]
    train = imp[imp["hour_dt"] < split_time]
    val = imp[imp["hour_dt"] >= split_time]
    print(f"split time: {split_time}")
    print(f"train: {len(train):,} rows | val: {len(val):,} rows")

    print()
    print("=" * 70)
    print("COLD START RATES (val-period entities unseen in train)")
    print("=" * 70)
    for col in ["character_id", "device_id", "device_ip", "site_id", "app_id"]:
        if col not in imp.columns:
            continue
        train_set = set(train[col].unique())
        val_col = val[col]
        unseen = ~val_col.isin(train_set)
        print(f"{col:15s}: {unseen.mean():.2%} of val rows are cold "
              f"(unseen {col} vs train)")

    # character age at impression time (proxy for "new" characters regardless of split)
    if "created_at" in chars.columns and "character_id" in imp.columns:
        chars["created_at_dt"] = pd.to_datetime(chars["created_at"], errors="coerce")
        merged = imp.merge(chars[["character_id", "created_at_dt", "num_interactions"]],
                            on="character_id", how="left")
        merged["char_age_days"] = (merged["hour_dt"] - merged["created_at_dt"]).dt.total_seconds() / 86400
        print()
        print("character age (days) at impression time — distribution:")
        print(merged["char_age_days"].describe())
        very_new = (merged["char_age_days"] <= 1).mean()
        print(f"\nimpressions where character is <=1 day old: {very_new:.2%}")
        print("\nCTR by character age bucket:")
        age_bucket = pd.cut(merged["char_age_days"],
                             bins=[-1, 1, 3, 7, 30, 90, 100000])
        print(merged.groupby(age_bucket, observed=True)["click"].agg(["mean", "count"]))

    print()
    print("=" * 70)
    print("DRIFT: CTR over time (finer grain than daily)")
    print("=" * 70)
    ctr_by_hour = imp.groupby("hour")["click"].mean()
    print(ctr_by_hour)

    print()
    print("=" * 70)
    print("DRIFT: character mix over time")
    print("=" * 70)
    # for each day, what share of impressions go to that day's top-10 characters?
    imp["date"] = imp["hour_dt"].dt.date
    for date, grp in imp.groupby("date"):
        vc = grp["character_id"].value_counts(normalize=True)
        print(f"{date}: top-10 characters = {vc.head(10).sum():.2%} of that day's impressions, "
              f"distinct characters seen = {grp['character_id'].nunique():,}")

    # do the SAME top characters stay on top across days, or does the leaderboard churn?
    daily_top10 = {date: set(grp["character_id"].value_counts().head(10).index)
                   for date, grp in imp.groupby("date")}
    dates_sorted = sorted(daily_top10.keys())
    print("\nday-over-day top-10 character overlap (churn signal):")
    for i in range(1, len(dates_sorted)):
        a, b = daily_top10[dates_sorted[i - 1]], daily_top10[dates_sorted[i]]
        overlap = len(a & b) / len(a | b) if (a | b) else np.nan
        print(f"{dates_sorted[i-1]} -> {dates_sorted[i]}: jaccard overlap = {overlap:.2f}")

    print()
    print("=" * 70)
    print("DRIFT: a couple of C-feature distributions over time")
    print("=" * 70)
    for col in ["C1", "site_category", "app_category", "device_type"]:
        if col not in imp.columns:
            continue
        print(f"\n{col} share by day (top 5 values only):")
        top_vals = imp[col].value_counts().head(5).index
        pivot = imp[imp[col].isin(top_vals)].groupby(["date", col]).size().unstack(fill_value=0)
        pivot = pivot.div(pivot.sum(axis=1), axis=0)
        print(pivot)

    print()

if __name__ == "__main__":
    main()