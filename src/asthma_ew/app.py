"""Step 7: the app, simulated minute by minute (in 5-minute checks).

This plays out the app logic on a person's timeline so the whole system
(watch model -> prompt -> peak flow -> blood test -> blood model -> alert) can
be scored the way a user would experience it.

Every 5 minutes the app looks at the watch model's 1-hour risk:

  low     keep watching
  rising  (awake) take an on-demand SpO2 reading; a drop makes it high
  high    (awake) prompt a check, unless in a quiet period after a normal
          check, in the 30-min cooldown after an alert, or a prompt went out
          in the last 15 min

SpO2 escalation (v0.5, any time): two readings in a row at or below 92%
(plus the skin-tone margin, if set) -> urgent alert at once.
Urgent tier (any time): risk high on 2 checks in a row AND a recent SpO2
drop, or (asleep) risk high with no recent SpO2 -> alert at once. Asleep and
not urgent: no prompt; ask for a morning check-in when the user wakes.

A prompt plays out like this (v0.5, mode="system"):
  not answered            missed (adherence); the app may prompt again
  peak-flow check (2 min), zone vs personal best:
    red    (<50%)         urgent alert at once, grade 3
    green  (>=80%)        no blood test; one recheck if the watch risk is very
                          high (a clash), otherwise a 2-hour quiet period
    yellow (50-79%)       blood test (Tasso+ draw, card + home reader):
      started, no values  device failure; re-prompt once, logged
      histamine at 20 min, S1P at 45 min; the blood model decides at 45 min
        confirm -> alert, grade = worst of blood model, yellow zone, SpO2;
                   30 min cooldown, second test 45-60 min later (second wave)
        normal  -> recheck peak flow 30 min later; still yellow or red -> alert
v0.7 (blood_test.role = late_response): the blood card no longer confirms or
grades anything. Yellow -> alert at once (grade 2, reliever), THEN one card
(at most one per 24 h) predicts a late reaction: S1P above the person's
baseline by more than the RCV (late.py) -> "late likely": 24 h of extra watch
sensitivity (high threshold x monitor_threshold_factor) and peak-flow checks
at 3 h and 6 h, each alerting if not green. Blood never cancels an alert.
Severity is the worst of the PEF zone, SpO2 at or below 92%, and the blood
model's severity outputs.

Other modes (comparators):
  "pef_only"     peak flow but no blood test (yellow -> alert, grade 2)
  "blood_only"   the v0.4 flow: blood test after every answered prompt
  "watch_only"   no check: the alert fires when the risk is high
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
    spo2_prev: np.ndarray = None  # the background reading before the latest one
    pef: np.ndarray = None        # hidden peak flow (share of personal best); read by PEF checks
    baseline_draws: np.ndarray = None   # times of scheduled baseline blood draws (count toward the cap)
    blood: dict = field(default_factory=dict)   # p_y_60, p_sev_moderate, p_sev_severe, p_wave per row


@dataclass
class Result:
    prompts: list = field(default_factory=list)   # dicts: t, kind, outcome
    alerts: list = field(default_factory=list)    # dicts: t, kind, grade
    waves: list = field(default_factory=list)     # second-wave warning times
    blood_tests: list = field(default_factory=list)   # times a blood test was taken (values returned)
    pef_checks: list = field(default_factory=list)    # times a peak-flow check was done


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
    cut = w.get("spo2_escalate_pct", -np.inf) + w.get("spo2_skin_tone_margin", 0)
    prev = tl.spo2_prev if tl.spo2_prev is not None else np.full(n, np.nan)
    low2 = (tl.spo2_value <= cut) & (prev <= cut) & (tl.spo2_age <= w["spo2_recent_max_age_min"])
    steps = np.union1d(np.union1d(np.flatnonzero(p >= thr_rise), wake), np.flatnonzero(low2))
    B = tl.blood

    late_role = bt.get("role") == "late_response" and mode == "system"
    lr = cfg.get("late_response", {})
    boost_until = -np.inf
    last_card = -np.inf

    def is_hi(i, now):
        f = lr.get("monitor_threshold_factor", 1.0) if now < boost_until else 1.0
        return p[i] >= thr_high * f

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

    pf = cfg.get("peak_flow", {})
    use_pef = mode in ("system", "pef_only") and tl.pef is not None and bool(pf)

    def zone_at(j):
        v = 100 * tl.pef[j] * (1 + rng.normal(0, pf["read_cv"]))
        return "green" if v >= pf["green_pct"] else "red" if v < pf["red_pct"] else "yellow"

    def late(t_prompt, kind, at):
        nonlocal cool
        res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "late"})
        res.alerts.append({"t": at, "kind": "late", "grade": 0})
        cool = at + cooldown
        return at

    base_t = np.asarray(tl.baseline_draws if tl.baseline_draws is not None else [], dtype=float)

    def blood_allowed(at):
        gap = bt.get("min_days_between", 0) * 1440
        cap = bt.get("max_per_year") or np.inf
        drawn = np.concatenate([base_t, np.asarray(res.blood_tests, dtype=float)])
        if len(drawn) and np.any((drawn > at - gap) & (drawn <= at)):
            return False
        return np.sum((drawn > at - 365 * 1440) & (drawn <= at)) < cap

    def alert(at, kind, g):
        nonlocal cool
        res.alerts.append({"t": at, "kind": kind, "grade": g})
        cool = at + cooldown

    def yellow_then_card(t_prompt, kind, done):
        """v0.7: alert first (reliever), then one card for the late reaction."""
        nonlocal boost_until, last_card
        res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "yellow"})
        alert(done, "pef", 2)
        if done - last_card < bt.get("card_gap_hours", 24) * 60 or "s1p_ratio" not in B:
            return done
        if rng.random() < bt["failure_rate"]:
            res.prompts.append({"t": done, "kind": "card", "outcome": "device_failure"})
            return done
        draw = done + rng.uniform(*bt["start_delay_min"])
        j = row_at(draw)
        if j is None:
            return done
        last_card = draw
        res.blood_tests.append(draw)
        result_t = draw + bt["result_delay_min"]
        from .late import rcv
        k = int(B["calm_n"][j]) if "calm_n" in B else 0
        if B["s1p_ratio"][j] - 1 > rcv(cfg, k):
            res.waves.append(result_t)
            boost_until = result_t + 60 * lr.get("monitor_hours", 24)
            for h in lr.get("pef_checks_after_h", []):
                at = draw + 60 * h
                jj = row_at(at)
                if jj is None or rng.random() >= answer_rate:
                    continue
                res.pef_checks.append(at)
                z = zone_at(jj)
                if z != "green":
                    res.alerts.append({"t": at + pf["check_min"], "kind": "late_check", "grade": 3 if z == "red" else 2})
        return result_t

    def take_test(t_prompt, kind, i_watch, allow_retest=True):
        """One prompt; returns the time the app is free again."""
        nonlocal quiet
        if rng.random() >= answer_rate:
            res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "missed"})
            return t_prompt
        start = t_prompt + rng.uniform(*bt["start_delay_min"])
        zone = None
        if use_pef and kind != "second":
            j = row_at(start)
            done = start + pf["check_min"]
            if j is None:
                return late(t_prompt, kind, done)
            res.pef_checks.append(start)
            zone = zone_at(j)
            if zone == "red":
                res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "red"})
                alert(done, "pef", 3)
                return done
            if zone == "green":
                res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "green"})
                if allow_retest and pr["retest_on_watch_clash"] and p[i_watch] >= thr_high * pr["clash_fraction"]:
                    return take_test(done + pf["recheck_after_min"], "retest", i_watch, allow_retest=False)
                quiet = done + pr["quiet_after_normal_min"]
                return done
            if mode == "pef_only":
                res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "yellow"})
                alert(done, "pef", 2)
                return done
            if late_role:
                return yellow_then_card(t_prompt, kind, done)
            start = done                      # yellow: blood test straight after the PEF check
        # ---- blood test (v0.6: at most one a month and max_per_year, baseline draws included)
        if not blood_allowed(start):
            if zone == "yellow":                 # no blood test left this month: the zone decides
                res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "yellow"})
                alert(start, "pef", 2)
                return start
            res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "no_blood"})
            quiet = start + pr["quiet_after_normal_min"]
            return start
        if rng.random() < bt["failure_rate"]:
            res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "device_failure"})
            if bt["reprompt_after_failure"] < 1:
                return start
            start += rng.uniform(*bt["start_delay_min"])
            kind = "reprompt"
            if rng.random() < bt["failure_rate"]:
                res.prompts.append({"t": start, "kind": kind, "outcome": "device_failure"})
                return start
        result_t = start + bt["result_delay_min"]
        j = row_at(start)
        if j is None:  # test taken once the attack had already started
            return late(t_prompt, kind, result_t)
        res.blood_tests.append(start)
        if kind == "second":    # the 45-60 min check after an alert: second-wave warning?
            res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "ok"})
            if B["p_wave"][j] >= al["wave_threshold"]:
                res.waves.append(result_t)
            return result_t
        if B["p_y_60"][j] >= thr_confirm:
            res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "high"})
            g = _grade(B["p_sev_moderate"][j], B["p_sev_severe"][j], spo2_recent(j, result_t), cfg)
            if zone == "yellow":
                g = max(g, 2)
            alert(result_t, "confirmed", g)
            if not bt.get("second_wave_test", True):
                return result_t
            second = result_t + rng.uniform(*pr["second_test_after_high_min"])
            return take_test(second, "second", j, allow_retest=False)
        res.prompts.append({"t": t_prompt, "kind": kind, "outcome": "normal"})
        if zone == "yellow":                  # blood normal but PEF low: recheck PEF
            again = result_t + pf["recheck_after_min"]
            j2 = row_at(again)
            if j2 is None:
                return late(t_prompt, "recheck", again)
            res.pef_checks.append(again)
            z2 = zone_at(j2)
            if z2 != "green":
                alert(again + pf["check_min"], "pef", 3 if z2 == "red" else 2)
                return again + pf["check_min"]
        elif allow_retest and pr["retest_on_watch_clash"] and p[i_watch] >= thr_high * pr["clash_fraction"]:
            return take_test(result_t, "retest", i_watch, allow_retest=False)
        quiet = result_t + pr["quiet_after_normal_min"]
        return result_t

    for i in steps:
        now = float(t[i])
        if now < busy:
            continue
        asleep = bool(tl.asleep[i])
        hi = bool(is_hi(i, now)) if late_role else bool(hi_arr[i])
        prev_hi = (bool(is_hi(i - 1, now)) if late_role else bool(hi_arr[i - 1])) if i > 0 else False
        persisted = hi and prev_hi and t[i] - t[i - 1] <= 5
        if not asleep and p[i] >= thr_rise and now - last_od >= w["spo2_on_demand_gap_min"]:
            od_t, last_od = now, now
            od_v = float(np.round(tl.spo2_true[i] + rng.normal(0, w["spo2_read_noise_sd"])))
        s_now = spo2_recent(i, now)
        drop = (not np.isnan(s_now)) and (s_now < sv["spo2_moderate_pct"]
                                          or tl.spo2_base[i] - s_now >= sv["spo2_drop_points"])
        urgent = persisted and (drop or (asleep and np.isnan(s_now)))
        if low2[i] and now >= cool:          # SpO2 at or below 92% twice in a row
            alert(now, "spo2", 3)
            continue
        if urgent and now >= cool:
            g = 3 if (not np.isnan(s_now) and s_now < sv["spo2_severe_pct"]) else 2
            alert(now, "urgent", g)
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


def score(res: Result, t: np.ndarray, onsets: np.ndarray, severity: np.ndarray, cfg: dict,
          worn_attack: np.ndarray | None = None) -> dict:
    """Event-level results for one person (what the user would experience).

    v0.6: an attack is caught by an attack alert 30 min to 24 h before onset
    (alerts.catch_window_min); an alert is false if no attack starts from 1 h
    before to 24 h after it. `worn_attack` marks attacks with the watch on for
    at least half of the 24 h before them (the team's "on worn days").
    """
    al = cfg["alerts"]
    before, after = al["false_alert_window_min"]
    c_lo, c_hi = al.get("catch_window_min", [0, 360])
    a_t = np.array([a["t"] for a in res.alerts if a["kind"] != "late"])
    a_g = np.array([a["grade"] for a in res.alerts if a["kind"] != "late"])
    a_k = [a["kind"] for a in res.alerts if a["kind"] != "late"]
    worn_attack = np.ones(len(onsets), bool) if worn_attack is None else np.asarray(worn_attack, bool)
    caught = caught1 = lead_ok = caught_w = 0
    leads, grades = [], []
    kinds = {"confirmed": 0, "urgent": 0, "watch": 0, "pef": 0, "spo2": 0}
    for o, s, wa in zip(onsets, severity, worn_attack):
        m = (a_t >= o - c_hi) & (a_t <= o - c_lo) if len(a_t) else np.zeros(0, bool)
        if m.any():
            caught += 1
            caught_w += bool(wa)
            first = np.flatnonzero(m)[np.argmin(a_t[m])]
            lead = o - a_t[first]
            leads.append(lead)
            lead_ok += lead >= al["lead_time_target_min"]
            caught1 += lead <= 60
            grades.append((int(s), int(a_g[first])))
            kinds[a_k[first]] = kinds.get(a_k[first], 0) + 1
    false = sum(not np.any((onsets >= a - before) & (onsets <= a + after)) for a in a_t)
    p_t = np.array([q["t"] for q in res.prompts if q["kind"] in ("risk", "morning")])
    non_attack = sum(not np.any((onsets >= x - before) & (onsets <= x + after)) for x in p_t)
    outcomes = [q["outcome"] for q in res.prompts]
    days = len(t) * cfg["targets"]["quiet_subsample_every"] / 1440
    return {
        "n_attacks": len(onsets), "caught": caught, "caught_1h": caught1, "lead_ok": lead_ok,
        "n_worn_attacks": int(worn_attack.sum()), "caught_worn": caught_w,
        "leads": leads, "grades": grades, "first_alert_kind": kinds,
        "n_alerts": len(a_t), "false_alerts": int(false), "days": days,
        "prompts": int(len(p_t)), "non_attack_prompts": int(non_attack),
        "tests_missed": outcomes.count("missed"), "device_failures": outcomes.count("device_failure"),
        "tests_taken": sum(o in ("high", "normal", "ok", "late", "green", "yellow", "red") for o in outcomes),
        "blood_tests": len(res.blood_tests), "pef_checks": len(res.pef_checks),
        "second_wave_warnings": len(res.waves),
    }
