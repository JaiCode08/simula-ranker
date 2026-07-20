from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ids = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = len(y)
    return float(sum((ids == i).sum() / total * abs(y[ids == i].mean() - p[ids == i].mean()) for i in range(bins) if (ids == i).any()))


def calibration_coefficients(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    logits = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, solver="lbfgs").fit(logits, y)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def probability_metrics(y, p, model: str, slice_name: str = "all") -> dict:
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    intercept, slope = calibration_coefficients(y, p) if len(np.unique(y)) == 2 else (np.nan, np.nan)
    return {
        "model": model, "slice": slice_name, "n": len(y), "clicks": int(y.sum()),
        "ctr": float(y.mean()), "log_loss": float(log_loss(y, p)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "brier": float(brier_score_loss(y, p)), "ece_15": expected_calibration_error(y, p),
        "calibration_intercept": intercept, "calibration_slope": slope,
    }


def bootstrap_logloss_ci(y, p, iterations: int = 200, seed: int = 42) -> tuple[float, float]:
    y, p = np.asarray(y), np.asarray(p)
    if len(y) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(iterations):
        idx = rng.integers(0, len(y), len(y))
        values.append(log_loss(y[idx], np.clip(p[idx], 1e-7, 1 - 1e-7), labels=[0, 1]))
    return tuple(float(x) for x in np.quantile(values, [0.025, 0.975]))


def decile_table(y, p) -> pd.DataFrame:
    frame = pd.DataFrame({"click": y, "pctr": p})
    frame["decile"] = pd.qcut(frame["pctr"].rank(method="first"), 10, labels=range(1, 11))
    result = frame.groupby("decile", observed=True).agg(n=("click", "size"), observed_ctr=("click", "mean"), mean_pctr=("pctr", "mean")).reset_index()
    result["lift_vs_global"] = result["observed_ctr"] / frame["click"].mean()
    return result
