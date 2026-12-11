import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import MODELS  # noqa: E402


def test_models_find_planted_effect():
    """Synthetic data: the SMS works only for clients with x0 > 0."""
    rng = np.random.default_rng(0)
    n = 20_000
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["x0", "x1", "x2"])
    t = rng.integers(0, 2, n)
    p = 0.3 + 0.3 * ((X["x0"] > 0) & (t == 1))
    y = (rng.random(n) < p).astype(int)
    for name, cls in MODELS.items():
        if name.startswith("Response"):
            continue
        u = cls(seed=0).fit(X, y, t).predict_uplift(X)
        assert u[X["x0"] > 0].mean() > u[X["x0"] <= 0].mean() + 0.15, name
