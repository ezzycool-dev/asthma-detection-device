"""Step 4: causal features, one row per minute.

"Causal" means every feature at minute t uses only data from minutes <= t,
because the phone never has future data. (Pandas `shift(k)` and trailing
`rolling` windows only look backwards.)

Watch signals (hr, rr), compared to your normal for rest, sleep or activity:
  value        latest reading (carried forward up to 10 min)
  pct          % change from personal baseline        <- "proportion" check
  z            change in units of the person's normal spread
  rate_<k>     change per minute over the last k minutes (15 and 1440 min)
  sd60         variability over the last hour
  hi_personal  z above 2                               <- "threshold" check
  hi_pop       above a population "high" value (safety backstop)
  q            quality score 0..1

SpO2 (sparse): latest reading, minutes since it was taken, z vs your normal,
change from the reading before, below 95% / below 92% flags.

Overnight (nightly summaries, available from 07:00 the next morning):
last night's median HR, 25th-percentile HR and median RR during sleep hours,
each as a z-score against your previous 14 nights; the 3-night HR trend; and
how old that summary is. Based on Huffaker 2018 (nocturnal HR was the
strongest predictor of asthma symptoms).

Context: steps over the last 10 min, active now, minutes since last active
(do vitals recover after exercise?), asleep, night.
Profile: self-rated severity, age range, BMI range, age at diagnosis, smoker.

The v0.1 comparator also gets continuous histamine and S1P features.

Columns starting with "app_" are not model inputs; the app simulator uses
them (e.g. your SpO2 normal, asleep flag).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ORDINALS = {
    "severity": {"Very mild": 0, "Mild": 1, "Moderate": 2, "Severe": 3, "Very severe": 4},
    "age_range": {"18-29yo": 0, "30-39yo": 1, "40-49yo": 2, "50+yo": 3},
    "bmi_range": {"Underweight": 0, "Normal": 1, "Pre-obesity": 2, "Obesity": 3},
    "age_diagnosed_range": {"0-6yo": 0, "7-11yo": 1, "12-18yo": 2, "19+yo": 3},
}
SPO2_CARRY_MIN = 180   # a reading older than 3 h is treated as missing


def profile_features(patient_row: pd.Series) -> dict:
    """Static profile features (AAMOS-00 proxies for the planned user profile)."""
    feats = {f"profile_{k}": m.get(patient_row.get(k), np.nan) for k, m in ORDINALS.items()}
    feats["profile_smoker"] = 0 if str(patient_row.get("smoker", "")).startswith("Never") else 1
    return feats


def _signal(feats: dict, g: pd.DataFrame, sig: str, f_cfg: dict) -> None:
    v = g[sig].ffill(limit=10)
    med, spread = g[f"{sig}_base"], g[f"{sig}_spread"]
    z = (v - med) / spread
    feats[f"{sig}_value"] = v
    feats[f"{sig}_z"] = z
    feats[f"{sig}_pct"] = 100 * (v - med) / med.abs().clip(lower=1e-3)
    for k in f_cfg["rate_spans_min"].get(sig, f_cfg["rate_spans_min"]["default"]):
        feats[f"{sig}_rate_{k}"] = (v - v.shift(k)) / k
    feats[f"{sig}_sd60"] = v.rolling(f_cfg["variability_window_min"], min_periods=10).std()
    feats[f"{sig}_hi_personal"] = (z > f_cfg["personal_threshold_z"]).astype(float)
    feats[f"{sig}_hi_pop"] = (v > f_cfg["population_high"][sig]).astype(float)
    feats[f"{sig}_q"] = g[f"q_{sig}"]
    feats[f"{sig}_base_w"] = g[f"{sig}_base_w"]


def _spo2(feats: dict, g: pd.DataFrame, cfg: dict) -> None:
    raw = g["spo2"]
    t = g["t"].astype(float)
    last_t = t.where(raw.notna()).ffill()
    age = t - last_t
    v = raw.ffill().where(age <= SPO2_CARRY_MIN)
    prev = raw.dropna().shift(1).reindex(raw.index).ffill().where(age <= SPO2_CARRY_MIN)
    sv = cfg["severity"]
    feats["spo2_value"] = v
    feats["spo2_age"] = age.where(age <= SPO2_CARRY_MIN)
    feats["spo2_z"] = (v - g["spo2_base"]) / g["spo2_spread"]
    feats["spo2_change"] = v - prev
    feats["spo2_lt_mod"] = (v < sv["spo2_moderate_pct"]).astype(float)
    feats["spo2_lt_sev"] = (v < sv["spo2_severe_pct"]).astype(float)


def _nightly(feats: dict, g: pd.DataFrame, cfg: dict) -> None:
    f = cfg["features"]
    t = g["t"].to_numpy()
    mod, day = t % 1440, t // 1440
    night_id = np.where(mod >= 23 * 60, day + 1, day)
    use = (g["is_night"].to_numpy() == 1) & g["hr"].notna().to_numpy()
    d = pd.DataFrame({"night": night_id[use], "hr": g["hr"].to_numpy()[use], "rr": g["rr"].to_numpy()[use]})
    s = d.groupby("night").agg(hr_med=("hr", "median"), hr_p25=("hr", lambda x: np.percentile(x, 25)),
                               rr_med=("rr", "median"), n=("hr", "size"))
    s = s[s["n"] >= f["night_min_minutes"]]
    names = ["night_hr_z", "night_hr_p25_z", "night_rr_z", "night_hr_trend3", "night_age_h"]
    if len(s) == 0:
        for c in names:
            feats[c] = np.full(len(t), np.nan)
        return
    k = f["night_baseline_nights"]
    for col, out in [("hr_med", "night_hr_z"), ("hr_p25", "night_hr_p25_z"), ("rr_med", "night_rr_z")]:
        past = s[col].shift(1)
        base = past.rolling(k, min_periods=3).median()
        spread = past.rolling(k, min_periods=3).apply(lambda x: 1.4826 * np.median(np.abs(x - np.median(x))), raw=True)
        s[out] = (s[col] - base) / spread.clip(lower=0.5)
    s["night_hr_trend3"] = s["night_hr_z"].rolling(3, min_periods=2).mean()
    avail = s.index.to_numpy() * 1440 + 7 * 60          # summary ready at 07:00
    i = np.searchsorted(avail, t, side="right") - 1
    ok = i >= 0
    age = np.where(ok, (t - avail[np.maximum(i, 0)]) / 60.0, np.nan)
    fresh = ok & (age <= 36)
    for c in names[:-1]:
        v = s[c].to_numpy()[np.maximum(i, 0)]
        feats[c] = np.where(fresh, v, np.nan)
    feats["night_age_h"] = np.where(fresh, age, np.nan)


def build(grid: pd.DataFrame, bases: list[tuple[str, pd.DataFrame]], cfg: dict,
          profile: dict | None = None, continuous: bool = True) -> pd.DataFrame:
    """Return the feature table for one user (same row order as `grid`).

    `bases` is a list of (key, baseline table) from baseline.compute, e.g.
    [("state", hr/rr baselines), ("is_night", spo2 + biomarker baselines)].
    """
    f_cfg = cfg["features"]
    g = grid
    for key, base in bases:
        g = g.merge(base, on=["day", key], how="left")
    feats = {"user_key": g["user_key"].to_numpy(), "t": g["t"].to_numpy()}

    for sig in f_cfg["watch_signals"]:
        _signal(feats, g, sig, f_cfg)
    _spo2(feats, g, cfg)
    _nightly(feats, g, cfg)
    if continuous:
        for sig in f_cfg["continuous_signals"]:
            _signal(feats, g, sig, f_cfg)

    active = g["active"].astype(float)
    t = g["t"].astype(float)
    last_active = t.where(active == 1).ffill()
    feats["ctx_steps10"] = g["steps"].rolling(10, min_periods=1).sum()
    feats["ctx_active"] = active
    feats["ctx_min_since_active"] = (t - last_active).clip(upper=720).fillna(720)
    feats["ctx_asleep"] = g["asleep"].astype(float)
    feats["ctx_night"] = g["is_night"].astype(float)
    for k, val in (profile or {}).items():
        feats[k] = val

    # For the app simulator only (not model inputs)
    feats["app_spo2_base"] = g["spo2_base"]
    feats["app_team_rule"] = team_rule(feats, g)
    ex = cfg["prompts"]["exercise_flag_window_min"]
    feats["app_exercise_recent"] = active.rolling(ex, min_periods=1).max()
    out = pd.DataFrame(feats)
    num = out.columns.difference(["user_key", "t"])
    out[num] = out[num].astype("float32")
    return out


def team_rule(feats: dict, g: pd.DataFrame, z: float = 2.0, block: int = 5) -> np.ndarray:
    """The team report's fixed detection rule (v0.5 comparator), 1 = prompt.

    HR AND RR both above +2 z in two back-to-back 5-min block means, OR SpO2
    below -2 z. The HR part is paused for 30 min after a reliever puff
    (salbutamol raises heart rate on its own); `puff_pause` comes from the
    AAMOS smart-inhaler log. Puffs are NOT given to the ML models: the attack
    labels are built from the same puffs, so they would leak the answer.
    """
    def two_blocks(x):
        m = pd.Series(x).rolling(block, min_periods=3).mean()
        return np.array((m > z) & (m.shift(block) > z), dtype=bool)

    hr = two_blocks(feats["hr_z"])
    if "puff_pause" in g:
        hr &= g["puff_pause"].to_numpy() == 0
    rr = two_blocks(feats["rr_z"])
    spo2 = (pd.Series(feats["spo2_z"]) < -z).to_numpy()
    return ((hr & rr) | spo2).astype(float)


GROUPS = {
    "watch": ("hr_", "rr_", "spo2_", "ctx_", "profile_", "night_"),
    "hr": ("hr_", "ctx_", "profile_", "night_hr", "night_age"),
    "continuous": ("hr_", "rr_", "spo2_", "ctx_", "profile_", "night_", "histamine_", "s1p_"),
}


def feature_columns(df: pd.DataFrame, only: str = "watch") -> list[str]:
    """Model input columns for one model: "watch", "hr" (HR-only) or "continuous" (v0.1)."""
    return [c for c in df.columns if c.startswith(GROUPS[only])]
