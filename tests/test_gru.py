"""The GRU watch model: windows only look backwards, and fit/predict shapes."""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from asthma_ew.gru import STATIC, WatchGRU, _person_arrays  # noqa: E402


def _frame(n=400, onset=1500):
    t = np.arange(0, n * 5, 5)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"user_key": 1, "t": t})
    for c in ["hr_z", "rr_z", "hr_rate_15", "rr_rate_15", "hr_sd60", "rr_sd60", "spo2_z",
              "ctx_active", "ctx_asleep", "ctx_night", "ctx_steps10", *STATIC]:
        df[c] = rng.normal(size=n)
    df["hr_q"] = df["rr_q"] = 1.0
    df["hr_value"] = 70.0
    df["spo2_age"] = 30.0
    tto = np.where(t < onset, onset - t, np.inf)
    df["time_to_onset"] = tto
    for h in (15, 60, 360, 1440):
        df[f"y_{h}"] = ((tto > 0) & (tto <= h)).astype(int)
    return df


def test_window_never_sees_the_future():
    df = _frame()
    grid, pos = _person_arrays(df, window=48)
    m = WatchGRU({"seed": 0, "gru": {"window_steps": 48}})
    w = m._windows(grid, pos[:3])
    assert w.shape == (3, 48, grid.shape[1])
    assert np.allclose(w[0, :-1], 0)                 # first check: only padding before it
    assert np.allclose(w[1, -1], grid[pos[1]])       # last step is the current check


def test_fit_and_predict_shapes():
    cfg = {"seed": 0, "targets": {"near_attack_min": 360}, "gru": {"epochs": 1, "window_steps": 12}}
    m = WatchGRU(cfg).fit([_frame(), _frame(onset=900)])
    p = m.predict(_frame())
    assert list(p.columns) == ["p_y_15", "p_y_60", "p_y_360", "p_y_1440"]
    assert len(p) == 400 and p.to_numpy().min() >= 0 and p.to_numpy().max() <= 1


def test_explain_returns_named_reasons():
    cfg = {"seed": 0, "targets": {"near_attack_min": 360}, "gru": {"epochs": 1, "window_steps": 12}}
    m = WatchGRU(cfg).fit([_frame(), _frame(onset=900)])
    reasons = m.explain(_frame(), [100, 200])
    assert len(reasons) == 2
    assert all(isinstance(name, str) and drop > 0 for r in reasons for name, drop in r)
