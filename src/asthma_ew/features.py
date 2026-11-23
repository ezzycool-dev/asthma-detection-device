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
    ex = cfg["prompts"]["exercise_flag_window_min"]
    feats["app_exercise_recent"] = active.rolling(ex, min_periods=1).max()
    out = pd.DataFrame(feats)
    num = out.columns.difference(["user_key", "t"])
    out[num] = out[num].astype("float32")
    return out


GROUPS = {
    "watch": ("hr_", "rr_", "spo2_", "ctx_", "profile_"),
    "hr": ("hr_", "ctx_", "profile_"),
    "continuous": ("hr_", "rr_", "spo2_", "ctx_", "profile_", "histamine_", "s1p_"),
}


def feature_columns(df: pd.DataFrame, only: str = "watch") -> list[str]:
    """Model input columns for one model: "watch", "hr" (HR-only) or "continuous" (v0.1)."""
    return [c for c in df.columns if c.startswith(GROUPS[only])]
