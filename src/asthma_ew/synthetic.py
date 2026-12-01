"""Step 2: synthetic histamine, S1P, breathing rate and SpO2 around real attacks.

No dataset pairs these signals with attack labels, so we attach
physiologically shaped synthetic signals to REAL AAMOS-00 people and attack
times. Each attack gets an allergen exposure 5-30 min before onset:

  histamine - plasma; fast spike ~10 min after exposure, clears with a ~15 min
              half-life (so a late test can miss it)
  S1P       - plasma; rises over ~45 min and stays up for hours, but only in
              "dual responders" (people who go on to a late response); the
              rise grows with attack severity. For dual responders about half
              of attacks are LATE responses: the exposure and early reaction
              happen 3-8 h before the attack, and S1P stays raised until it
              arrives (the "second wave"). Exercise also raises S1P a little.
  RR        - drifts up in the last hour before onset; also rises with activity
  SpO2      - falls from ~30 min before onset, more for more severe attacks
  overnight - for a share of attacks, HR and RR during sleep creep up over the
              1-3 nights before onset (Huffaker 2018; size is an assumption),
              added on top of the real AAMOS heart rate

What the app actually SEES (the model never gets the hidden curves):
  hr, rr     every minute (from the watch)
  spo2       only now and then: background readings while still, about every
             30 min; on-demand readings are taken later by the app simulator
  histamine, s1p   only when a blood test is taken (app simulator)

The hidden "true" curves are kept as hist_true, s1p_true and spo2_true so the
app simulator can read them at the moment of a test or an on-demand SpO2
reading. Continuous noisy copies (histamine, s1p) are kept only for the v0.1
comparator (the old implant design).

Some exposures cause a histamine blip with no attack, so a high histamine
value alone does not always mean an attack.

All shapes and numbers come from configs/default.yaml.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEVERITY_SCALE = {1: 0.8, 2: 1.0, 3: 1.3}


def _spike(t: np.ndarray, start: float, rise: float, halflife: float) -> np.ndarray:
    """0 before `start`, linear rise to 1 over `rise` min, then exponential decay."""
    x = t - start
    out = np.zeros_like(t, dtype=float)
    up = (x >= 0) & (x < rise)
    out[up] = x[up] / rise
    down = x >= rise
    out[down] = 0.5 ** ((x[down] - rise) / halflife)
    return out


def _plateau(t: np.ndarray, start: float, rise: float, hold: float, fall: float) -> np.ndarray:
    """Rise over `rise`, hold for `hold`, fall back linearly over `fall` (minutes)."""
    x = t - start
    out = np.zeros_like(t, dtype=float)
    out = np.where((x >= 0) & (x < rise), x / rise, out)
    out = np.where((x >= rise) & (x < rise + hold), 1.0, out)
    tail = (x >= rise + hold) & (x < rise + hold + fall)
    out = np.where(tail, 1 - (x - rise - hold) / fall, out)
    return np.clip(out, 0, 1)


def user_profile(rng: np.random.Generator, cfg: dict) -> dict:
    """Random per-person physiology (baselines, dual-responder status)."""
    s = cfg["synthetic"]
    h, p, r, o = s["histamine"], s["s1p"], s["rr"], s["spo2"]
    return {
        "hist_base": max(0.05, rng.normal(h["baseline_mean"], h["baseline_sd"])),
        "s1p_base": max(0.4, rng.normal(p["baseline_mean"], p["baseline_sd"])),
        "rr_day": rng.normal(r["day_mean"], 1.0),
        "rr_night": rng.normal(r["night_mean"], 1.0),
        "spo2_day": float(np.clip(rng.normal(o["day_mean"], o["person_sd"]), 94.5, 99.5)),
        "dual_responder": bool(rng.random() < p["dual_responder_prob"]),
    }


def generate(grid: pd.DataFrame, episodes: pd.DataFrame, cfg: dict, rng: np.random.Generator):
    """Add the synthetic signals to one user's minute grid.

    Returns (grid_with_signals, profile). The profile holds the person's random
    physiology and the attack type of each episode (kept for analysis only,
    never given to the model).
    """
    s = cfg["synthetic"]
    h, p, rr_cfg, o = s["histamine"], s["s1p"], s["rr"], s["spo2"]
    t = grid["t"].to_numpy(dtype=float)
    n = len(t)
    prof = user_profile(rng, cfg)
    minute_of_day = t % 1440
    night = grid["is_night"].to_numpy() == 1

    hist = np.full(n, prof["hist_base"]) + h["circadian_amp"] * np.sin(2 * np.pi * minute_of_day / 1440)
    s1p = np.full(n, prof["s1p_base"])
    rr = np.where(night, prof["rr_night"], prof["rr_day"]).astype(float)
    spo2 = np.where(night, prof["spo2_day"] + o["night_offset"], prof["spo2_day"]).astype(float)

    lead_lo, lead_hi = s["exposure_lead_min"]
    late_lo, late_hi = s["late_lead_hours"]
    kinds, exposures = [], []
    for _, e in episodes.iterrows():
        sev = int(e["severity"])
        k = SEVERITY_SCALE[sev]
        onset = float(e["onset_t"])
        late = prof["dual_responder"] and rng.random() < s["late_response_prob"]
        kinds.append("late" if late else "early")
        if late:  # early reaction hours before, then the late attack (the "second wave")
            exposure = onset - 60 * rng.uniform(late_lo, late_hi)
        else:
            exposure = onset - rng.uniform(lead_lo, lead_hi)
        exposures.append(exposure)
        peak = max(prof["hist_base"] * 1.5, rng.normal(h["peak_mean"], h["peak_sd"])) * k
        hist += (peak - prof["hist_base"]) * _spike(t, exposure, h["rise_min"], h["decay_halflife_min"])
        rise = max(0.05, rng.normal(p["rise_pct_mean"], p["rise_pct_sd"])) * k
        if not prof["dual_responder"]:
            rise *= 0.2
        hold = max(p["persist_hours"] * 60, onset - exposure + 120)  # S1P stays up through the attack
        s1p += prof["s1p_base"] * rise * _plateau(t, exposure, p["rise_min"], hold, 120)
        rr_start = max(exposure, onset - 60)  # breathing changes in the last hour before onset
        rr += rr_cfg["attack_rise"] * k * _plateau(t, rr_start, onset - rr_start + 30, 120, 240)
        drop = o["attack_drop"][sev] * rng.uniform(0.7, 1.3)
        spo2 -= drop * _plateau(t, onset - o["drop_start_min"], o["drop_start_min"] + 30, 120, 240)

    # Overnight change in the nights before some attacks (sleep minutes only)
    noc = s.get("nocturnal", {})
    hr_add = np.zeros(n)
    if noc.get("enabled", False):
        sleeping = night | (grid["asleep"].to_numpy() == 1)
        for _, e in episodes.iterrows():
            if rng.random() >= noc["share"]:
                continue
            onset = float(e["onset_t"])
            start = onset - 1440 * rng.uniform(*noc["nights_before"])
            ramp = np.clip((t - start) / max(onset - start, 1), 0, 1) * (t < onset + 360)
            k = SEVERITY_SCALE[int(e["severity"])]
            hr_add += noc["hr_rise"] * k * ramp * sleeping
            rr += noc["rr_rise"] * k * ramp * sleeping

    # Exposures with no attack: a smaller histamine blip only
    weeks = n / (7 * 1440)
    for _ in range(rng.poisson(s["false_exposure_per_week"] * weeks)):
        start = rng.uniform(t[0], t[-1])
        blip = rng.uniform(0.3, 0.6) * (h["peak_mean"] - prof["hist_base"])
        hist += blip * _spike(t, start, h["rise_min"], h["decay_halflife_min"])

    # Activity raises RR, and exercise raises plasma S1P for ~30 min after
    active = grid["active"].to_numpy() == 1
    rr += rr_cfg["activity_rise"] * active * rng.uniform(0.5, 1.0, n)
    recent_active = pd.Series(active.astype(float)).rolling(30, min_periods=1).max().to_numpy()
    s1p += prof["s1p_base"] * p["exercise_rise_pct"] * recent_active

    out = grid.copy()
    out["hist_true"] = hist
    out["s1p_true"] = s1p
    out["spo2_true"] = np.clip(spo2 + rng.normal(0, o["noise_sd"], n), 80, 100)
    # v0.1 comparator: continuous implant readings
    out["histamine"] = hist + rng.normal(0, h["noise_sd"], n)
    out["s1p"] = s1p + rng.normal(0, p["noise_sd"], n)
    out["rr"] = rr + rng.normal(0, rr_cfg["sd"], n)
    out["hr"] = out["hr"] + hr_add          # NaN (watch off) stays NaN

    # Background SpO2. v0.4: tried every 30 min, only while still and worn.
    # v0.5 (research watch): one value per 5 min whenever worn; fewer usable
    # readings while moving (motion artifact).
    w = cfg["wearable"]
    worn = (grid["q_hr"] > 0).to_numpy()
    still = (grid["activity"].isin(["sedentary", "sleep", "other"])).to_numpy() & worn
    slot = (t % w["spo2_background_interval_min"]) == 0
    if w.get("spo2_continuous", False):
        ok_p = np.where(still, w["spo2_background_success"], w["spo2_active_success"])
        took = slot & worn & (rng.random(n) < ok_p)
    else:
        took = slot & still & (rng.random(n) < w["spo2_background_success"])
    reading = np.minimum(np.round(out["spo2_true"].to_numpy() + rng.normal(0, w["spo2_read_noise_sd"], n)), 100)
    out["spo2"] = np.where(took, reading, np.nan)

    # Quality: RR comes from the watch, so it shares the HR quality; the
    # continuous comparator assumes ~1% dropouts.
    for name in ["histamine", "s1p"]:
        q = np.where(rng.random(n) < 0.01, 0.0, 1.0)
        out[f"q_{name}"] = q
        out.loc[q == 0, name] = np.nan
    out["q_rr"] = out["q_hr"]
    out.loc[out["q_rr"] == 0, "rr"] = np.nan
    out["q_spo2"] = out["spo2"].notna().astype(float)
    out["pef_true"] = _pef(t, grid, episodes, cfg, kinds, exposures)
    prof["episode_kind"] = kinds
    return out, prof


def _pef(t: np.ndarray, grid: pd.DataFrame, episodes: pd.DataFrame, cfg: dict,
         kinds: list | None = None, exposures: list | None = None) -> np.ndarray:
    """Hidden peak flow as a share of personal best (v0.5). Read only by the PEF
    checks the app asks for after a prompt. Uses its own random stream so the
    other signals match v0.4 for the same seed.

    Three parts: (1) a slow fall over the days before an attack (FACET diary
    data, Tattersfield 1999); (2) for late responses, the early-phase dip right
    after the exposure hours before onset (dual allergic response); (3) the
    main fall with the breathing change around onset. Sizes are assumptions
    (configs/default.yaml, synthetic.pef).
    """
    pc = cfg["synthetic"].get("pef")
    if not pc:
        return np.full(len(t), np.nan)
    rng = np.random.default_rng([cfg["seed"], int(grid["user_key"].iloc[0]), 5])
    days = (t // 1440).astype(int)
    d0 = days.min()
    daily = rng.normal(0, pc["day_sd"], days.max() - d0 + 1)
    pef = rng.uniform(*pc["person_mean"]) + daily[days - d0]
    kinds = kinds or ["early"] * len(episodes)
    exposures = exposures or [np.nan] * len(episodes)
    for (_, e), kind, ex in zip(episodes.iterrows(), kinds, exposures):
        onset, sev = float(e["onset_t"]), int(e["severity"])
        k = SEVERITY_SCALE[sev]
        pre = 1440 * pc.get("pre_days", 0)
        if pre:
            ramp = np.clip((t - (onset - pre)) / pre, 0, 1) * (t < onset + 360)
            pef = pef - pc.get("pre_drop", 0) * k * ramp
        if kind == "late" and not np.isnan(ex):
            dip = pc.get("early_phase_drop", 0) * k * rng.uniform(0.7, 1.3)
            pef = pef - dip * _plateau(t, ex + 10, 20, 30, 60)
        drop = pc["attack_drop"][sev] * rng.uniform(0.8, 1.2)
        start = onset - pc["drop_start_min"] * rng.uniform(0.5, 1.0)
        pef = pef - drop * _plateau(t, start, onset - start + 30, 120, 240)
    return np.clip(pef, 0.15, 1.1)
