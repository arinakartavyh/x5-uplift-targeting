"""Uplift model zoo: one place where every approach is defined.

Each model exposes fit(X, y, t) and predict_uplift(X) so the
evaluation code does not need to know how a model works inside.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

LGB_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
    n_jobs=4,
)


def _clf(seed: int) -> LGBMClassifier:
    return LGBMClassifier(random_state=seed, **LGB_PARAMS)


class ResponseModel:
    """Not an uplift model: P(buy | SMS). Shows what classic targeting does."""

    def __init__(self, seed=0):
        self.m = _clf(seed)

    def fit(self, X, y, t):
        self.m.fit(X[t == 1], y[t == 1])
        return self

    def predict_uplift(self, X):
        return self.m.predict_proba(X)[:, 1]


class SLearner:
    """One model with the treatment flag as a feature; uplift = p(t=1) - p(t=0)."""

    def __init__(self, seed=0):
        self.m = _clf(seed)

    def fit(self, X, y, t):
        self.m.fit(X.assign(treatment=t), y)
        return self

    def predict_uplift(self, X):
        p1 = self.m.predict_proba(X.assign(treatment=1))[:, 1]
        p0 = self.m.predict_proba(X.assign(treatment=0))[:, 1]
        return p1 - p0


class TLearner:
    """Two independent models: one on treated, one on control."""

    def __init__(self, seed=0):
        self.m1, self.m0 = _clf(seed), _clf(seed + 1)

    def fit(self, X, y, t):
        self.m1.fit(X[t == 1], y[t == 1])
        self.m0.fit(X[t == 0], y[t == 0])
        return self

    def predict_uplift(self, X):
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class ClassTransformation:
    """Z = 1 if (t=1, y=1) or (t=0, y=0). With a 50/50 split uplift = 2 P(Z=1) - 1."""

    def __init__(self, seed=0):
        self.m = _clf(seed)

    def fit(self, X, y, t):
        self.p_t = float(np.mean(t))
        z = (y == t).astype(int)
        self.m.fit(X, z)
        return self

    def predict_uplift(self, X):
        return 2 * self.m.predict_proba(X)[:, 1] - 1


class XLearner:
    """Kuenzel et al. (2019): imputed individual effects, then two regressors,
    mixed with the propensity (constant here, because treatment was random)."""

    def __init__(self, seed=0):
        from lightgbm import LGBMRegressor
        self.m1, self.m0 = _clf(seed), _clf(seed + 1)
        reg = {k: v for k, v in LGB_PARAMS.items()}
        self.r1 = LGBMRegressor(random_state=seed + 2, **reg)
        self.r0 = LGBMRegressor(random_state=seed + 3, **reg)

    def fit(self, X, y, t):
        X1, y1 = X[t == 1], y[t == 1]
        X0, y0 = X[t == 0], y[t == 0]
        self.m1.fit(X1, y1)
        self.m0.fit(X0, y0)
        d1 = y1 - self.m0.predict_proba(X1)[:, 1]
        d0 = self.m1.predict_proba(X0)[:, 1] - y0
        self.r1.fit(X1, d1)
        self.r0.fit(X0, d0)
        self.p_t = float(np.mean(t))
        return self

    def predict_uplift(self, X):
        g = self.p_t
        return g * self.r0.predict(X) + (1 - g) * self.r1.predict(X)


MODELS = {
    "Response model (not uplift)": ResponseModel,
    "S-learner": SLearner,
    "T-learner": TLearner,
    "Class transformation": ClassTransformation,
    "X-learner": XLearner,
}


def prepare_X(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=["client_id", "treatment_flg", "target"])
    X["gender"] = X["gender"].astype("category")
    return X
