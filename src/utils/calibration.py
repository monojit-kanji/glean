"""Post-hoc calibrators fitted on the validation split (paper Sec. 3.2 Eq. 11 and Table 5).

Beta calibration (Kull et al., 2017):
    p_hat = sigmoid(a * ln p - b * ln(1 - p) + c)
fitted by logistic regression on [ln p, -ln(1-p)]; if a or b comes out negative the
corresponding feature is dropped and the fit repeated, which keeps the map monotone
(so AUROC is unchanged), as recommended by Kull et al.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-7


def _clip(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


class BetaCalibrator:
    def fit(self, p, y):
        p, y = _clip(p), np.asarray(y).astype(int)
        X = np.stack([np.log(p), -np.log(1 - p)], axis=1)
        keep = [0, 1]
        for _ in range(2):
            lr = LogisticRegression(C=1e6, max_iter=10000).fit(X[:, keep], y)
            coef = dict(zip(keep, lr.coef_[0]))
            neg = [k for k, v in coef.items() if v < 0]
            if not neg:
                break
            keep = [k for k in keep if k not in neg]
            if not keep:
                lr = None
                break
        self.a = float(coef.get(0, 0.0)) if lr is not None and 0 in keep else 0.0
        self.b = float(coef.get(1, 0.0)) if lr is not None and 1 in keep else 0.0
        self.c = float(lr.intercept_[0]) if lr is not None else float(np.log((y.mean() + EPS) / (1 - y.mean() + EPS)))
        return self

    def transform(self, p):
        p = _clip(p)
        z = self.a * np.log(p) - self.b * np.log(1 - p) + self.c
        return 1.0 / (1.0 + np.exp(-z))

    def params(self):
        return {"a": self.a, "b": self.b, "c": self.c}


class TemperatureCalibrator:
    def fit(self, p, y):
        p, y = _clip(p), np.asarray(y).astype(float)
        logit = np.log(p / (1 - p))

        def nll(t):
            q = _clip(1.0 / (1.0 + np.exp(-logit / t)))
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

        self.t = float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)
        return self

    def transform(self, p):
        p = _clip(p)
        return 1.0 / (1.0 + np.exp(-np.log(p / (1 - p)) / self.t))

    def params(self):
        return {"temperature": self.t}


class IsotonicCalibrator:
    def fit(self, p, y):
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.asarray(p, float), y)
        return self

    def transform(self, p):
        return self.iso.predict(np.asarray(p, float))

    def params(self):
        return {}


CALIBRATORS = {"beta": BetaCalibrator, "temperature": TemperatureCalibrator, "isotonic": IsotonicCalibrator}
