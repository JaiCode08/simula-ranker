from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


@dataclass
class ProbabilityCalibrator:
    method: str
    model: object | None = None

    def predict(self, p):
        p = np.clip(np.asarray(p), 1e-7, 1 - 1e-7)
        if self.method == "none":
            return p
        if self.method == "sigmoid":
            logits = np.log(p / (1 - p)).reshape(-1, 1)
            return self.model.predict_proba(logits)[:, 1]
        return np.clip(self.model.predict(p), 0, 1)


def fit_calibrators(y, p) -> list[ProbabilityCalibrator]:
    p = np.clip(np.asarray(p), 1e-7, 1 - 1e-7)
    sigmoid = LogisticRegression(C=1e6, solver="lbfgs").fit(np.log(p / (1 - p)).reshape(-1, 1), y)
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(p, y)
    return [ProbabilityCalibrator("none"), ProbabilityCalibrator("sigmoid", sigmoid), ProbabilityCalibrator("isotonic", isotonic)]
