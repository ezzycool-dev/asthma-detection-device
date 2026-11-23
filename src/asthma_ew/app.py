"""Step 7: the app, simulated minute by minute (in 5-minute checks).

This plays out the v0.2 app logic on a person's timeline so the whole system
(watch model -> prompt -> person -> blood test -> blood model -> alert) can be
scored the way a user would experience it.

Every 5 minutes the app looks at the watch model's 1-hour risk:

  low     keep watching
  rising  (awake) take an on-demand SpO2 reading; a drop makes it high
  high    (awake) prompt a blood test, unless in a quiet period after a
          normal test, in the 30-min cooldown after an alert, or a prompt
          went out in the last 15 min

Urgent tier (any time): risk high on 2 checks in a row AND a recent SpO2
drop, or (asleep) risk high with no recent SpO2 -> alert at once, never
waiting for a test. Asleep and not urgent: no prompt; ask for a morning
check-in test when the user wakes.

A prompt plays out like this:
  not answered        missed test (adherence); the app may prompt again
  started, no values  device failure; re-prompt once, logged
  2 values            result 10 min after the start; the blood model decides
      confirm   -> attack alert with severity (blood model + SpO2), 30 min
                   cooldown, second test 45-60 min later (second wave)
      normal    -> one retest if the watch risk is very high (a clash),
                   otherwise a 2-hour quiet period
  The second test (45-60 min after an alert) can raise a second-wave warning.

mode="watch_only" skips the blood test: the alert fires when the risk is high
(used for the watch-only, 2-of-3 rule and v0.1 continuous comparators).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Timeline:
    """Everything the simulator needs for one person, one row per 5-min check."""
    t: np.ndarray                 # minutes
    p: np.ndarray                 # watch (or comparator) risk
    asleep: np.ndarray
    spo2_value: np.ndarray        # latest background reading
    spo2_age: np.ndarray          # minutes since it
    spo2_base: np.ndarray         # your SpO2 normal
    spo2_true: np.ndarray         # hidden; read by on-demand readings
    blood: dict = field(default_factory=dict)   # p_y_60, p_sev_moderate, p_sev_severe, p_wave per row


@dataclass
class Result:
    prompts: list = field(default_factory=list)   # dicts: t, kind, outcome
    alerts: list = field(default_factory=list)    # dicts: t, kind, grade
    waves: list = field(default_factory=list)     # second-wave warning times


def _grade(p_mod: float, p_sev: float, spo2: float, cfg: dict) -> int:
    th, sv = cfg["alerts"]["severity_threshold"], cfg["severity"]
    g = 3 if p_sev >= th else 2 if p_mod >= th else 1
    if not np.isnan(spo2):
        g = max(g, 3 if spo2 < sv["spo2_severe_pct"] else 2 if spo2 < sv["spo2_moderate_pct"] else 1)
    return g


def simulate(tl: Timeline, cfg: dict, thr_high: float, thr_confirm: float, answer_rate: float,
             rng: np.random.Generator, mode: str = "system") -> Result:
    pr, bt, al, w, sv = cfg["prompts"], cfg["blood_test"], cfg["alerts"], cfg["wearable"], cfg["severity"]
    t, p, n = tl.t, tl.p, len(tl.t)
    res = Result()
    cooldown = al["cooldown_min"]

    if mode == "watch_only":
        until = -np.inf
        for i in np.flatnonzero(p >= thr_high):
            if t[i] >= until:
                res.alerts.append({"t": float(t[i]), "kind": "watch", "grade": 1})
                until = t[i] + cooldown
        return res

    thr_rise = thr_high * al["rising_fraction"]
    hi_arr = p >= thr_high
    wake = np.flatnonzero((tl.asleep[1:] == 0) & (tl.asleep[:-1] == 1)) + 1
    steps = np.union1d(np.flatnonzero(p >= thr_rise), wake)
    B = tl.blood

    busy = quiet = cool = last_prompt = last_od = -np.inf
    od_t, od_v = -np.inf, np.nan
    morning_due = False

    def spo2_recent(i, now):
        bg_ok = tl.spo2_age[i] <= w["spo2_recent_max_age_min"]
        bg_t = now - tl.spo2_age[i] if bg_ok else -np.inf
        if now - od_t <= w["spo2_recent_max_age_min"] and od_t >= bg_t:
            return od_v
        return tl.spo2_value[i] if bg_ok else np.nan

    def row_at(time):
        j = int(np.searchsorted(t, time, side="left"))
        return j if j < n and t[j] - time <= 5 else None   # None: attack under way (no row)

    def take_test(t_prompt, kind, i_watch, allow_retest=True):
        """One prompt; returns the time the app is free again."""
        nonlocal quiet, cool
        if rng.random() >= answer_rate:
            res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "missed"})
            return t_prompt
        start = t_prompt + rng.uniform(*bt["start_delay_min"])
        outcome = "ok"
        if rng.random() < bt["failure_rate"]:
            res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "device_failure"})
            if bt["reprompt_after_failure"] < 1:
                return start
            start += rng.uniform(*bt["start_delay_min"])
            kind, outcome = "reprompt", "ok"
            if rng.random() < bt["failure_rate"]:
                res.prompts.append({"t": start, "kind": kind, "outcome": "device_failure"})
                return start
        result_t = start + bt["result_delay_min"]
        j = row_at(start)
        if j is None:  # test taken once the attack had already started
            res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "late"})
            res.alerts.append({"t": result_t, "kind": "late", "grade": 0})
            cool = result_t + cooldown
            return result_t
        if kind == "second":    # the 45-60 min check after an alert: second-wave warning?
            res.prompts.append({"t": t_prompt, "kind": kind, "outcome": outcome})
            if B["p_wave"][j] >= al["wave_threshold"]:
                res.waves.append(result_t)
            return result_t
        if B["p_y_60"][j] >= thr_confirm:
            res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "high"})
            g = _grade(B["p_sev_moderate"][j], B["p_sev_severe"][j], spo2_recent(j, result_t), cfg)
            res.alerts.append({"t": result_t, "kind": "confirmed", "grade": g})
            cool = result_t + cooldown
            second = result_t + rng.uniform(*pr["second_test_after_high_min"])
            return take_test(second, "second", j, allow_retest=False)
        res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "normal"})
        if allow_retest and pr["retest_on_watch_clash"] and p[i_watch] >= thr_high * pr["clash_fraction"]:
            return take_test(result_t, "retest", i_watch, allow_retest=False)
        quiet = result_t + pr["quiet_after_normal_min"]
        return result_t

    for i in steps:
        now = float(t[i])
        if now < busy:
            continue
        asleep = bool(tl.asleep[i])
        hi = bool(hi_arr[i])
        persisted = hi and i > 0 and hi_arr[i - 1] and t[i] - t[i - 1] <= 5
        if not asleep and p[i] >= thr_rise and now - last_od >= w["spo2_on_demand_gap_min"]:
            od_t, last_od = now, now
            od_v = float(np.round(tl.spo2_true[i] + rng.normal(0, w["spo2_read_noise_sd"])))
        s_now = spo2_recent(i, now)
        drop = (not np.isnan(s_now)) and (s_now < sv["spo2_moderate_pct"]
                                          or tl.spo2_base[i] - s_now >= sv["spo2_drop_points"])
        urgent = persisted and (drop or (asleep and np.isnan(s_now)))
        if urgent and now >= cool:
            g = 3 if (not np.isnan(s_now) and s_now < sv["spo2_severe_pct"]) else 2
            res.alerts.append({"t": now, "kind": "urgent", "grade": g})
            cool = now + cooldown
            continue
        if asleep:
            if persisted:
                morning_due = True
            continue
        if drop and p[i] >= thr_rise:
            hi = True            # rising + SpO2 drop -> treat as high
        if morning_due:
            morning_due = False
            last_prompt = now
            busy = take_test(now, "morning", i)
        elif hi and now >= quiet and now >= cool and now - last_prompt >= pr["min_gap_min"]:
            last_prompt = now
            busy = take_test(now, "risk", i)
    return res


def score(res: Result, t: np.ndarray, onsets: np.ndarray, severity: np.ndarray, cfg: dict) -> dict:
    """Event-level results for one person (what the user would experience)."""
    al = cfg["alerts"]
    before, after = al["false_alert_window_min"]
    a_t = np.array([a["t"] for a in res.alerts if a["kind"] != "late"])
    a_g = np.array([a["grade"] for a in res.alerts if a["kind"] != "late"])
    a_k = [a["kind"] for a in res.alerts if a["kind"] != "late"]
    caught6 = caught1 = lead15 = 0
    leads, grades = [], []
    kinds = {"confirmed": 0, "urgent": 0, "watch": 0}
    for o, s in zip(onsets, severity):
        m = (a_t >= o - 360) & (a_t < o) if len(a_t) else np.zeros(0, bool)
        if m.any():
            caught6 += 1
            first = np.flatnonzero(m)[np.argmin(a_t[m])]
            lead = o - a_t[first]
            leads.append(lead)
            lead15 += lead >= al["lead_time_target_min"]
            caught1 += lead <= 60
            grades.append((int(s), int(a_g[first])))
            kinds[a_k[first]] += 1
    false = sum(not np.any((onsets >= a - before) & (onsets <= a + after)) for a in a_t)
    p_t = np.array([q["t"] for q in res.prompts if q["kind"] in ("risk", "morning")])
    non_attack = sum(not np.any((onsets >= x - before) & (onsets <= x + after)) for x in p_t)
    outcomes = [q["outcome"] for q in res.prompts]
    days = len(t) * cfg["targets"]["quiet_subsample_every"] / 1440
    return {
        "n_attacks": len(onsets), "caught_6h": caught6, "caught_1h": caught1, "lead_ge_15": lead15,
        "leads": leads, "grades": grades, "first_alert_kind": kinds,
        "n_alerts": len(a_t), "false_alerts": int(false), "days": days,
        "prompts": int(len(p_t)), "non_attack_prompts": int(non_attack),
        "tests_missed": outcomes.count("missed"), "device_failures": outcomes.count("device_failure"),
        "tests_taken": sum(o in ("high", "normal", "ok", "late") for o in outcomes),
        "second_wave_warnings": len(res.waves),
    }
