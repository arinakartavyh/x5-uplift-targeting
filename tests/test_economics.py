import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from economics import incremental_rate, profit_curve  # noqa: E402


def test_incremental_rate():
    y = np.array([1, 1, 0, 0, 1, 0])
    t = np.array([1, 1, 1, 0, 0, 0])
    assert np.isclose(incremental_rate(y, t), 2 / 3 - 1 / 3)


def test_profit_curve_prefers_responders():
    # Clients 0-3 react to the SMS, clients 4-7 buy regardless of it.
    y = np.array([1, 1, 0, 0, 1, 1, 1, 1])
    t = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    good_score = np.array([8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
    cur = profit_curve(y, t, good_score, value=100, cost=1, shares=[0.5, 1.0])
    assert np.isclose(cur.loc[0, "incr_rate"], 1.0)
    assert np.isclose(cur.loc[0, "profit_per_client"], 0.5 * (100 - 1))
    assert cur.loc[0, "profit_per_client"] > cur.loc[1, "profit_per_client"]


def test_profit_is_negative_when_sms_costs_more_than_it_brings():
    y = np.array([1, 0, 1, 0])
    t = np.array([1, 1, 0, 0])
    cur = profit_curve(y, t, np.arange(4.0), value=10, cost=1, shares=[1.0])
    assert cur.loc[0, "profit_per_client"] < 0
