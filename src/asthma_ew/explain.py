"""Step 8: "Why now?" explanations.

Every alert shows the few inputs that pushed the risk up the most, in plain
language. The tree model gives each feature's contribution to a prediction
(LightGBM `pred_contrib`), so no extra model is needed.
"""

from __future__ import annotations

import pandas as pd

NAMES = {"hr": "heart rate", "rr": "breathing rate", "spo2": "blood oxygen (SpO2)", "histamine": "histamine", "s1p": "S1P",
         "blood": "blood test"}


def describe(feature: str, value: float) -> str:
    sig, _, kind = feature.partition("_")
    name = NAMES.get(sig)
    if name is None:
        if feature == "ctx_active":
            return "you are not moving much" if value < 0.5 else "you are active"
        if feature == "ctx_night":
            return "it is night-time"
        if feature == "ctx_min_since_active":
            return "vitals have not settled since you stopped moving" if value < 60 else "you have been resting"
        extra = _day_env_night(feature, value)
        return extra or feature.replace("_", " ")
    if kind == "z":
        return f"{name} is {value:+.1f} spreads from your normal"
    if kind == "pct":
        return f"{name} is {value:+.0f}% from your normal"
    if kind.startswith("rate_"):
        span = kind.split("_")[1]
        return f"{name} is {'rising' if value > 0 else 'falling'} over the last {span} min"
    if kind == "hi_personal":
        return f"{name} is above your personal threshold"
    if kind == "hi_pop":
        return f"{name} is above the general high range"
    if kind == "base_w":
        return f"your {name} normal is still being learned" if value < 1 else f"your {name} normal is fully learned"
    if kind == "q":
        return f"{name} signal quality is {'good' if value >= 0.7 else 'poor'}"
    if kind == "sd60":
        return f"{name} has been unusually changeable over the last hour"
    if kind == "value":
        if sig == "spo2":
            return f"{name} is {value:.0f}%"
        return f"{name} level is {value:.2f}" if sig in ("histamine", "s1p") else f"{name} is {value:.0f}"
    if kind == "age":
        return f"last {name} reading was {value:.0f} min ago"
    if kind in ("lt_mod", "lt_sev"):
        return f"{name} is below {'95' if kind == 'lt_mod' else '92'}%"
    if sig == "blood":
        what = "histamine" if "hist" in kind else "S1P"
        if "ratio" in kind:
            return f"{what} is {value:.1f}x your calm level"
        if "diff" in kind:
            return f"{what} is {value:+.2f} above your calm level"
        return f"blood test {kind.replace('_', ' ')}"
    return f"{name} ({kind.replace('_', ' ')})"


POLLEN_WORD = {1: "low", 2: "moderate", 3: "high", 4: "very high"}
ENV_WORD = {"pollen_max": "pollen", "grass_pollen": "grass pollen", "tree_pollen": "tree pollen",
            "weed_pollen": "weed pollen", "aqi": "air quality index", "pm2_5": "fine particles (PM2.5)",
            "pm10": "particles (PM10)", "o3": "ozone", "no2": "nitrogen dioxide", "so2": "sulphur dioxide",
            "co": "carbon monoxide", "temperature": "temperature", "humidity": "humidity",
            "pressure": "air pressure", "wind_speed": "wind"}


def _day_env_night(feature: str, value: float) -> str | None:
    """Plain words for the v0.6 day-scale, environment and overnight features."""
    if feature.startswith("env_"):
        base = feature[4:]
        suffix = ""
        for sfx, words in (("_d1", " changed since yesterday"), ("_m3", " over the last 3 days")):
            if base.endswith(sfx):
                base, suffix = base[: -len(sfx)], words
        name = ENV_WORD.get(base, base.replace("_", " "))
        if "pollen" in base and not suffix and value == value:
            return f"{name} is {POLLEN_WORD.get(int(round(value)), 'raised')} today"
        return f"{name}{suffix or ' is unusual today'}"
    day = {"day_hr_z24": "heart rate has been above your normal over the last 24 h",
           "day_hr_z6": "heart rate has been above your normal over the last 6 h",
           "day_hr_z24_trend": "your 24-h heart rate is higher than the day before",
           "day_steps24_rel": "you have been less active than usual today",
           "day_active24_rel": "you have been less active than usual today",
           "day_asleep24_rel": "your sleep was different from usual",
           "night_hr_z": "last night's sleeping heart rate was above your normal",
           "night_hr_p25_z": "last night's lowest heart rate was above your normal",
           "night_rr_z": "last night's breathing rate was above your normal",
           "night_hr_trend3": "sleeping heart rate has risen over 3 nights",
           "night_age_h": "the overnight reading is recent"}
    return day.get(feature)


def why_now(contrib_row: pd.Series, feature_row: pd.Series, k: int = 3) -> list[str]:
    """Top-k reasons that raised the risk for one prediction."""
    top = contrib_row[contrib_row > 0].sort_values(ascending=False).head(k)
    return [describe(f, float(feature_row[f])) for f in top.index]
