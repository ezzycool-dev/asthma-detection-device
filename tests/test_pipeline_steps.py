"""Grid, synthetic signals, baselines, features, targets: shape and no look-ahead."""

import numpy as np

from asthma_ew import baseline, dataset, features, synthetic
from asthma_ew.data import minute_grid


def _build(cfg, watch_user, episodes, seed=1):
    g = minute_grid(watch_user)
    g, prof = synthetic.generate(g, episodes, cfg, np.random.default_rng(seed))
    f = cfg["features"]
    bases = [("state", baseline.compute(g, episodes, f["watch_signals"], cfg, key="state")),
             ("is_night", baseline.compute(g, episodes, ["spo2", *f["continuous_signals"]], cfg, key="is_night"))]
    return g, bases, features.build(g, bases, cfg)


def test_quality_is_zero_when_watch_not_worn(watch_user):
    g = minute_grid(watch_user)
    assert (g.loc[g["t"].between(1000, 1059), "q_hr"] == 0).all()
    assert g.loc[g["t"].between(1000, 1059), "hr"].isna().all()


def test_histamine_rises_before_onset(cfg, watch_user, episodes):
    g = minute_grid(watch_user)
    g, prof = synthetic.generate(g, episodes, cfg, np.random.default_rng(3))
    onset = episodes["onset_t"].iloc[0]
    # early responses spike right before onset; late responses spiked hours earlier
    window = g.loc[g["t"].between(onset - 8 * 60, onset), "hist_true"].max()
    assert window > prof["hist_base"] * 1.5


def test_spo2_falls_with_severe_attack_and_is_sparse(cfg, watch_user, episodes):
    g = minute_grid(watch_user)
    g, _ = synthetic.generate(g, episodes, cfg, np.random.default_rng(4))
    severe = episodes["onset_t"].iloc[1]
    calm = g.loc[g["t"].between(severe - 600, severe - 300), "spo2_true"].mean()
    during = g.loc[g["t"].between(severe + 20, severe + 60), "spo2_true"].mean()
    assert calm - during > 3
    assert g["spo2"].notna().mean() <= 0.2          # v0.5: at most one stored reading per 5 min
    assert "wheeze" not in g.columns


def test_baseline_uses_only_past_days(cfg, watch_user, episodes):
    _, bases, _ = _build(cfg, watch_user, episodes)
    b = bases[0][1]
    # day 0 has no past data -> pure population prior (personal weight 0)
    assert b.loc[b["day"] == 0, "hr_base_w"].max() == 0
    # later days blend in personal data
    assert b.loc[b["day"] == 10, "hr_base_w"].max() > 0


def test_activity_has_its_own_normal(cfg, watch_user, episodes):
    _, bases, _ = _build(cfg, watch_user, episodes)
    b = bases[0][1]
    assert set(b["state"]) == {0, 1, 2}
    # with no activity data the active normal stays at the population value (higher HR)
    assert b.loc[b["state"] == 2, "hr_base"].mean() > b.loc[b["state"] == 0, "hr_base"].mean()


def test_features_have_no_look_ahead(cfg, watch_user, episodes):
    """Changing the future must not change features at an earlier minute."""
    g, bases, f1 = _build(cfg, watch_user, episodes)
    g2 = g.copy()
    cut = 12 * 1440
    g2.loc[g2["t"] > cut, ["hr", "rr", "spo2", "histamine", "s1p"]] *= 0.9
    f2 = features.build(g2, bases, cfg)
    cols = [c for c in f1.columns if c not in ("user_key", "t")]
    a = f1.loc[f1["t"] <= cut, cols].to_numpy()
    c = f2.loc[f2["t"] <= cut, cols].to_numpy()
    assert np.allclose(a, c, equal_nan=True)


def test_watch_model_never_sees_blood_values(cfg, watch_user, episodes):
    _, _, f = _build(cfg, watch_user, episodes)
    cols = features.feature_columns(f, "watch")
    assert not any(c.startswith(("histamine", "s1p", "blood", "app_")) for c in cols)
    assert any(c.startswith("spo2_") for c in cols)
    assert all(c.startswith(("hr_", "ctx_", "profile_", "night_hr", "night_age")) for c in features.feature_columns(f, "hr"))
    assert "night_rr_z" in cols and "night_rr_z" not in features.feature_columns(f, "hr")


def test_overnight_change_before_attack_and_summary_is_next_morning(cfg, watch_user, episodes):
    import copy
    c = copy.deepcopy(cfg)
    c["synthetic"]["nocturnal"].update({"share": 1.0, "hr_rise": 10.0, "nights_before": [3, 3]})
    g = minute_grid(watch_user)
    base_hr = g["hr"].copy()
    g2, _ = synthetic.generate(g, episodes, c, np.random.default_rng(5))
    onset = episodes["onset_t"].iloc[0]
    night_before = (g2["t"] > onset - 1440) & (g2["t"] < onset) & (g2["is_night"] == 1)
    assert (g2.loc[night_before, "hr"] - base_hr[night_before]).mean() > 3
    assert np.allclose(g2.loc[g2["t"] < onset - 4 * 1440, "hr"], base_hr[g2["t"] < onset - 4 * 1440], equal_nan=True)
    f = cfg["features"]
    bases = [("state", baseline.compute(g2, episodes, f["watch_signals"], c, key="state")),
             ("is_night", baseline.compute(g2, episodes, ["spo2", *f["continuous_signals"]], c, key="is_night"))]
    feats = features.build(g2, bases, c).set_index("t")
    day = int(onset // 1440)
    assert feats.loc[day * 1440 + 7 * 60, "night_age_h"] == 0          # last night's summary appears at 07:00
    assert feats.loc[day * 1440 + 7 * 60, "night_hr_z"] > 2             # and shows the overnight rise


def test_targets_and_exclusion(cfg, watch_user, episodes):
    _, _, f = _build(cfg, watch_user, episodes)
    rows = dataset.add_targets(f, episodes, cfg)
    onset = episodes["onset_t"].iloc[0]
    r = rows.set_index("t")
    assert r.loc[onset - 10, "y_15"] == 1 and r.loc[onset - 10, "sev_moderate"] == 1
    assert r.loc[onset - 30, "y_15"] == 0 and r.loc[onset - 30, "y_60"] == 1
    assert onset + 10 not in r.index          # minutes during an attack are dropped
    sev_onset = episodes["onset_t"].iloc[1]
    assert r.loc[sev_onset - 5, "sev_severe"] == 1
