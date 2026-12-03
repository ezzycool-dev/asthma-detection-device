"""Step 6b: the blood test - calm tests, calm baseline and the blood model.

The blood test (v0.5: Tasso+ upper-arm draw, card + home reader) returns 2 final values per test (histamine, S1P);
averaging, blank subtraction and reliability checks happen inside the device,
so here a test result is just the true plasma value at the moment the test is
started, plus the device's remaining measurement noise.

Calm baseline
  v0.5: the daily calm test is OFF by default (calm_test.per_day: 0), because
  the team limits blood tests to the ones a yellow peak-flow zone calls for
  (~12 a year). v0.5.1: three baseline draws at onboarding (days 0, 3, 6)
  and one refresh every 90 days give a personal baseline (blended with the
  population value until there are 3). With per_day: 1
  it works as in v0.4: once a day at a fixed time (10:00) the user is asked for a calm test. The
  blood baseline is the median of the last 14 calm tests (histamine follows a
  24-hour cycle, so the time is fixed). Calm tests are skipped while asleep,
  within 30 min of exercise, or during an attack. With fewer than 3 calm tests
  the baseline is blended with a population value.

Blood model (one LightGBM classifier per output), run at every test:
  y_60          attack within 60 min of the test     -> confirm / not
  sev_moderate  coming attack at least moderate      -> severity grade
  sev_severe    coming attack severe                 -> severity grade / EMS
  wave          attack 1-8 h after the test          -> second-wave warning
Inputs: the two values, each compared to your calm baseline (ratio and
difference), how many calm tests the baseline uses, the exercise flag, a
below-detection-limit flag, plus the watch features at the time of the test.

Training examples: test times from the training people, every 5 minutes
within 8 h before an attack plus 3% of all other times, so the model sees
tests taken both near attacks and on ordinary days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BLOOD_HEADS = ["y_60", "sev_moderate", "sev_severe", "wave"]


def calm_tests(hidden: dict, episodes: pd.DataFrame, cfg: dict, rng: np.random.Generator,
               answer_rate: float) -> pd.DataFrame:
    """Simulated daily calm tests for one person: columns t, hist, s1p."""
    c, bt = cfg["calm_test"], cfg["blood_test"]
    t0, n = hidden["t0"], len(hidden["hist_true"])
    days = np.arange(t0 // 1440, (t0 + n) // 1440 + 1)
    if not c.get("per_day", 1):
        # v0.5.1: no daily calm test; a few scheduled baseline draws instead
        # (onboarding days, then a refresh every N days). A draw that can't be
        # taken (asleep, after exercise, during an attack) moves to the next day.
        plan = list(c.get("onboarding_days", []))
        every = c.get("refresh_every_days")
        if every:
            plan += list(range(every, len(days), every))
        if not plan:
            return pd.DataFrame({"t": np.zeros(0), "hist": np.zeros(0), "s1p": np.zeros(0)})
        picked = []
        for d in plan:
            for k in range(c.get("retry_days", 3)):
                tt = (days[0] + d + k) * 1440 + c["minute_of_day"]
                if not (t0 <= tt < t0 + n):
                    break
                i = int(tt - t0)
                busy = any(e["onset_t"] <= tt < e["onset_t"] + cfg["targets"]["exclude_after_onset_min"]
                           for _, e in episodes.iterrows())
                if hidden["asleep"][i] == 0 and hidden["exercise_recent"][i] == 0 and not busy:
                    picked.append(tt)
                    break
        times = np.array(sorted(set(picked)), dtype=float)
    else:
        times = days * 1440 + c["minute_of_day"]
        times = times[(times >= t0) & (times < t0 + n)]
    idx = (times - t0).astype(int)
    ok = (hidden["asleep"][idx] == 0) & (hidden["exercise_recent"][idx] == 0)
    for _, e in episodes.iterrows():
        ok &= ~((times >= e["onset_t"]) & (times < e["onset_t"] + cfg["targets"]["exclude_after_onset_min"]))
    ok &= rng.random(len(times)) < answer_rate
    ok &= rng.random(len(times)) >= bt["failure_rate"]
    idx = idx[ok]
    cv = bt["measurement_cv"]
    return pd.DataFrame({
        "t": times[ok].astype(float),
        "hist": hidden["hist_true"][idx] * (1 + rng.normal(0, cv, len(idx))),
        "s1p": hidden["s1p_true"][idx] * (1 + rng.normal(0, cv, len(idx))),
    })


def calm_baseline(calm: pd.DataFrame, t: np.ndarray, cfg: dict) -> pd.DataFrame:
    """Calm baseline in force at each time t (only tests strictly before t)."""
    c = cfg["calm_test"]
    k_max, need = c["baseline_tests"], c["min_tests"]
    ch, cs = calm["hist"].to_numpy(), calm["s1p"].to_numpy()
    pop_h, pop_s = c["population"]["histamine"], c["population"]["s1p"]
    after_h, after_s, after_n = [pop_h], [pop_s], [0]
    for k in range(1, len(calm) + 1):
        lo = max(0, k - k_max)
        m = k - lo
        w = min(1.0, m / need)
        after_h.append(w * np.median(ch[lo:k]) + (1 - w) * pop_h)
        after_s.append(w * np.median(cs[lo:k]) + (1 - w) * pop_s)
        after_n.append(m)
    i = np.searchsorted(calm["t"].to_numpy(), np.asarray(t, dtype=float), side="left")
    return pd.DataFrame({"base_hist": np.array(after_h)[i], "base_s1p": np.array(after_s)[i],
                         "calm_n": np.array(after_n)[i]})


def targets_at(t: np.ndarray, episodes: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Answer key for a test taken at time t."""
    t = np.asarray(t, dtype=float)
    eps = episodes.sort_values("onset_t")
    onsets, sev = eps["onset_t"].to_numpy(dtype=float), eps["severity"].to_numpy()
    lo, hi = cfg["targets"]["second_wave_min"]
    out = pd.DataFrame(index=range(len(t)))
    if len(onsets) == 0:
        for c in ["y_60", "y_360", "sev_moderate", "sev_severe", "wave"]:
            out[c] = np.zeros(len(t), dtype="int8")
        return out
    i = np.searchsorted(onsets, t, side="right")
    has = i < len(onsets)
    tto = np.where(has, onsets[np.minimum(i, len(onsets) - 1)] - t, np.inf)
    nsev = np.where(has, sev[np.minimum(i, len(sev) - 1)], 0)
    out["y_60"] = (tto <= 60).astype("int8")
    out["y_360"] = (tto <= 360).astype("int8")
    out["sev_moderate"] = ((tto <= 360) & (nsev >= 2)).astype("int8")
    out["sev_severe"] = ((tto <= 360) & (nsev >= 3)).astype("int8")
    out["wave"] = ((tto > lo) & (tto <= hi)).astype("int8")
    return out


def blood_frame(watch_rows: pd.DataFrame, hist: np.ndarray, s1p: np.ndarray, base: pd.DataFrame,
                lod: float | None) -> pd.DataFrame:
    """Blood-model inputs for tests taken at the times of `watch_rows`."""
    hist = np.asarray(hist, dtype=float).copy()
    below = np.zeros(len(hist))
    if lod is not None:
        below = (hist < lod).astype(float)
        hist[below == 1] = np.nan    # the device reports "below detection limit", no number
    bh, bs = base["base_hist"].to_numpy(), base["base_s1p"].to_numpy()
    out = watch_rows.reset_index(drop=True).copy()
    out["blood_hist"] = hist
    out["blood_s1p"] = s1p
    out["blood_hist_ratio"] = hist / np.maximum(bh, 1e-3)
    out["blood_s1p_ratio"] = s1p / np.maximum(bs, 1e-3)
    out["blood_hist_diff"] = hist - bh
    out["blood_s1p_diff"] = s1p - bs
    out["blood_hist_below_lod"] = below
    out["blood_calm_n"] = base["calm_n"].to_numpy()
    out["blood_exercise"] = out["app_exercise_recent"]
    return out


def measure(hidden: dict, t: np.ndarray, cfg: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Device readings for tests started at times t."""
    idx = (np.asarray(t) - hidden["t0"]).astype(int)
    cv = cfg["blood_test"]["measurement_cv"] / np.sqrt(cfg["blood_test"].get("replicates", 1))
    h = hidden["hist_true"][idx] * (1 + rng.normal(0, cv, len(idx)))
    s = hidden["s1p_true"][idx] * (1 + rng.normal(0, cv, len(idx)))
    return h, s


def training_events(rows: pd.DataFrame, hidden: dict, episodes: pd.DataFrame, calm: pd.DataFrame, cfg: dict,
                    rng: np.random.Generator, lod: float | None) -> pd.DataFrame:
    """Simulated tests for one training person, with inputs and answer key."""
    bt = cfg["blood_training"]
    near = rows["time_to_onset"].to_numpy() <= bt["near_min"]
    pick = near | (rng.random(len(rows)) < bt["quiet_share"])
    r = rows.loc[pick].reset_index(drop=True)
    t = r["t"].to_numpy(dtype=float)
    h, s = measure(hidden, t, cfg, rng)
    out = blood_frame(r, h, s, calm_baseline(calm, t, cfg), lod)
    y = targets_at(t, episodes, cfg)
    for c in y.columns:
        out[c] = y[c].to_numpy()
    return out


def blood_columns(df: pd.DataFrame, watch_cols: list[str]) -> list[str]:
    return [c for c in df.columns if c.startswith("blood_")] + list(watch_cols)
