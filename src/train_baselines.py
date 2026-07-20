from __future__ import annotations

from dataclasses import dataclass
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

from .metrics import probability_metrics

HASH_COLUMNS = [
    "banner_pos", "site_id", "site_domain", "site_category", "app_id", "app_domain",
    "app_category", "device_id", "device_ip", "device_model", "device_type", "device_conn_type",
    "C1", "C14", "C15", "C16", "C17", "C18", "C19", "C20", "C21",
    "character_id", "safety_tier", "creator_type",
]


@dataclass
class GroupPrior:
    alpha: float
    global_ctr: float
    levels: list[list[str]]
    tables: list[pd.Series]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        result = np.full(len(frame), self.global_ctr, dtype="float64")
        # Apply broad fallbacks first, then let more specific groups override.
        for columns, table in zip(self.levels, self.tables):
            keys = pd.MultiIndex.from_frame(frame[columns]) if len(columns) > 1 else frame[columns[0]]
            values = table.reindex(keys).to_numpy()
            found = ~np.isnan(values)
            result[found] = values[found]
        return result


def fit_group_prior(train: pd.DataFrame, alpha: float) -> GroupPrior:
    global_ctr = float(train["click"].mean())
    levels = [["app_category"], ["app_category", "site_category"], ["app_category", "site_category", "banner_pos"]]
    tables = []
    for columns in levels:
        grouped = train.groupby(columns, observed=True)["click"].agg(["sum", "count"])
        tables.append((grouped["sum"] + alpha * global_ctr) / (grouped["count"] + alpha))
    return GroupPrior(alpha, global_ctr, levels, tables)


def select_group_alpha(train: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    boundary = pd.Timestamp("2014-10-27 00:00", tz="UTC")
    fit, tune = train[train["hour_dt"] < boundary], train[train["hour_dt"] >= boundary]
    rows = []
    for alpha in (25.0, 100.0, 500.0):
        model = fit_group_prior(fit, alpha)
        rows.append(probability_metrics(tune["click"], model.predict(tune), f"group_prior_alpha_{alpha:g}"))
    scores = pd.DataFrame(rows)
    return float(scores.loc[scores["log_loss"].idxmin(), "model"].rsplit("_", 1)[1]), scores


def token_rows(frame: pd.DataFrame):
    values = frame[HASH_COLUMNS].astype(str)
    hours = frame["hour_dt"].dt.hour.to_numpy()
    weekdays = frame["hour_dt"].dt.dayofweek.to_numpy()
    turns = frame["conversation_turn"].to_numpy()
    for index, row in enumerate(values.itertuples(index=False, name=None)):
        tokens = [f"{column}={value}" for column, value in zip(HASH_COLUMNS, row)]
        tokens += [f"app_site={row[4]}|{row[1]}", f"app_char={row[4]}|{row[21]}", f"site_char={row[1]}|{row[21]}"]
        turn_bucket = "1" if turns[index] == 1 else "2_3" if turns[index] <= 3 else "4_10" if turns[index] <= 10 else "11_plus"
        tokens += [f"hour={hours[index]}", f"weekday={weekdays[index]}", f"turn={turn_bucket}"]
        yield tokens


def fit_hashed_logistic(train: pd.DataFrame, batch_size: int = 100_000):
    hasher = FeatureHasher(n_features=2**19, input_type="string", alternate_sign=False)
    model = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-4, random_state=42, average=True)
    for start in range(0, len(train), batch_size):
        batch = train.iloc[start:start + batch_size]
        model.partial_fit(hasher.transform(token_rows(batch)), batch["click"].to_numpy(), classes=np.array([0, 1]))
    return {"hasher": hasher, "model": model, "columns": HASH_COLUMNS}


def predict_hashed(bundle, frame: pd.DataFrame, batch_size: int = 100_000) -> np.ndarray:
    predictions = []
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start:start + batch_size]
        predictions.append(bundle["model"].predict_proba(bundle["hasher"].transform(token_rows(batch)))[:, 1])
    return np.concatenate(predictions)


def save_baseline_models(global_ctr, group, hashed, model_dir) -> None:
    (model_dir / "global_prior.json").write_text(json.dumps({"training_ctr": global_ctr}, indent=2), encoding="utf-8")
    joblib.dump(group, model_dir / "group_prior.pkl")
    joblib.dump(hashed, model_dir / "hashed_logistic.pkl")
