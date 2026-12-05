"""App simulator (prompts, outcomes, night mode) and blood-test helpers."""

import numpy as np
import pandas as pd

from asthma_ew import blood
from asthma_ew.app import Timeline, score, simulate


def _timeline(n_days=2, asleep=None, spo2=97.0, p=None, confirm=0.0):
    t = np.arange(0, n_days * 1440, 5, dtype=float)
    n = len(t)
    return Timeline(
        t=t, p=np.zeros(n) if p is None else p, asleep=np.zeros(n) if asleep is None else asleep,
        spo2_value=np.full(n, spo2), spo2_age=np.full(n, 10.0), spo2_base=np.full(n, 97.0),
        spo2_true=np.full(n, spo2),
        blood={"p_y_60": np.full(n, confirm), "p_sev_moderate": np.zeros(n), "p_sev_severe": np.zeros(n),
               "p_wave": np.zeros(n)},
    )


def _v06(cfg):
    # the v0.6 flow: blood confirms the alert, one test a month, 12 a year
    return {**cfg, "blood_test": {**cfg["blood_test"], "role": "confirm", "min_days_between": 30,
                                  "max_per_year": 12}}


def _quiet_cfg(cfg):
    # mechanics tests: no failures, no monthly blood cap, second-wave test on
    cfg = {**cfg, "blood_test": {**cfg["blood_test"], "failure_rate": 0.0, "min_days_between": 0,
                                 "max_per_year": 10 ** 6, "second_wave_test": True}}
    return cfg


def test_low_risk_means_no_prompts(cfg):
    res = simulate(_timeline(), cfg, 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert res.prompts == [] and res.alerts == []


def test_high_risk_prompts_and_confirmed_test_alerts(cfg):
    tl = _timeline()
    tl.p[(tl.t >= 600) & (tl.t < 700)] = 0.9
    tl.blood["p_y_60"][:] = 0.9
    res = simulate(tl, _quiet_cfg(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0))
    first = res.prompts[0]
    assert first["kind"] == "risk" and first["outcome"] == "high"
    a = res.alerts[0]
    assert a["kind"] == "confirmed" and 600 + 47 <= a["t"] <= 600 + 65   # start delay 2-20 + 45 min (S1P result)
    assert any(q["kind"] == "second" for q in res.prompts)               # second-wave check follows


def test_normal_result_starts_quiet_period(cfg):
    tl = _timeline()
    tl.p[(tl.t >= 600) & (tl.t < 900)] = 0.6      # high, but not a clash (< 2x threshold)
    res = simulate(tl, _quiet_cfg(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0))
    risk = [q for q in res.prompts if q["kind"] == "risk"]
    assert risk[0]["outcome"] == "normal"
    assert all(b["t"] >= a["t"] + 120 for a, b in zip(risk, risk[1:]))   # 2 h quiet after a normal test
    assert res.alerts == []


def test_clash_gets_one_retest(cfg):
    tl = _timeline()
    tl.p[(tl.t >= 600) & (tl.t < 620)] = 0.95     # watch very sure, blood normal
    res = simulate(tl, _quiet_cfg(cfg), 0.4, 0.5, 1.0, np.random.default_rng(0))
    kinds = [q["kind"] for q in res.prompts]
    assert kinds.count("retest") == 1


def test_missed_tests_when_nobody_answers(cfg):
    tl = _timeline()
    tl.p[(tl.t >= 600) & (tl.t < 700)] = 0.9
    res = simulate(tl, cfg, 0.5, 0.5, 0.0, np.random.default_rng(0))
    assert res.prompts and all(q["outcome"] == "missed" for q in res.prompts)
    gaps = np.diff([q["t"] for q in res.prompts])
    assert (gaps >= cfg["prompts"]["min_gap_min"]).all()


def test_device_failure_is_reprompted_once(cfg):
    c = {**cfg, "blood_test": {**cfg["blood_test"], "failure_rate": 1.0}}
    tl = _timeline()
    tl.p[(tl.t >= 600) & (tl.t < 610)] = 0.9
    res = simulate(tl, c, 0.5, 0.5, 1.0, np.random.default_rng(0))
    fails = [q for q in res.prompts if q["outcome"] == "device_failure"]
    assert len(fails) == 2 and fails[1]["kind"] == "reprompt"


def test_no_prompts_while_asleep_but_urgent_alert_and_morning_checkin(cfg):
    asleep = np.zeros(576)
    asleep[:84] = 1                               # asleep until 07:00
    tl = _timeline(asleep=asleep)
    tl.p[(tl.t >= 120) & (tl.t < 140)] = 0.9      # high at 2 am, SpO2 normal -> not urgent
    res = simulate(tl, _quiet_cfg(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert res.alerts == []
    assert [q["kind"] for q in res.prompts][0] == "morning" and res.prompts[0]["t"] == 420

    low = _timeline(asleep=asleep, spo2=91.0)
    low.p[(low.t >= 120) & (low.t < 140)] = 0.9   # high + SpO2 drop at night -> urgent, no test
    res = simulate(low, _quiet_cfg(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert res.alerts[0]["kind"] == "urgent" and res.alerts[0]["grade"] == 3
    assert res.alerts[0]["t"] == 125              # second high check in a row


def test_score_counts_caught_false_and_grades(cfg):
    from asthma_ew.app import Result
    res = Result(alerts=[{"t": 970.0, "kind": "confirmed", "grade": 2},
                         {"t": 2500.0, "kind": "confirmed", "grade": 1}],
                 prompts=[{"t": 950.0, "kind": "risk", "outcome": "high"}])
    s = score(res, np.arange(0, 3000, 5, dtype=float), np.array([1000.0]), np.array([3]), cfg)
    assert s["caught"] == 1 and s["lead_ok"] == 1 and s["leads"] == [30.0]
    assert s["false_alerts"] == 1 and s["grades"] == [(3, 2)] and s["non_attack_prompts"] == 0


def test_calm_baseline_uses_only_earlier_tests(cfg):
    calm = pd.DataFrame({"t": [100.0, 200.0, 300.0, 400.0], "hist": [0.2, 0.3, 0.4, 5.0],
                         "s1p": [1.0, 1.0, 1.0, 1.0]})
    b = blood.calm_baseline(calm, np.array([50.0, 350.0, 450.0]), cfg)
    assert b["calm_n"].tolist() == [0, 3, 4]
    assert b["base_hist"].iloc[0] == cfg["calm_test"]["population"]["histamine"]
    assert np.isclose(b["base_hist"].iloc[1], 0.3)


def test_targets_at_marks_second_wave(cfg):
    eps = pd.DataFrame({"onset_t": [1000.0], "severity": [3]})
    y = blood.targets_at(np.array([970.0, 700.0, 100.0]), eps, cfg)
    assert y["y_60"].tolist() == [1, 0, 0]
    assert y["wave"].tolist() == [0, 1, 0]          # 5 h before -> second wave
    assert y["sev_severe"].tolist() == [1, 1, 0]


def test_detection_limit_hides_low_histamine(cfg):
    rows = pd.DataFrame({"t": [0.0, 5.0], "app_exercise_recent": [0.0, 1.0]})
    base = pd.DataFrame({"base_hist": [0.2, 0.2], "base_s1p": [1.0, 1.0], "calm_n": [5, 5]})
    f = blood.blood_frame(rows, np.array([0.3, 1.5]), np.array([1.0, 1.2]), base, lod=1.0)
    assert np.isnan(f["blood_hist"].iloc[0]) and f["blood_hist_below_lod"].tolist() == [1.0, 0.0]
    assert f["blood_exercise"].tolist() == [0.0, 1.0]


def test_no_prompts_while_watch_is_off(cfg):
    """Design: watch off -> mark missing, never prompt from a no-data state."""
    from asthma_ew.pipeline import UserData, timeline
    n = 288
    t = np.arange(0, n * 5, 5, dtype=float)
    hr = np.full(n, 70.0)
    hr[100:200] = np.nan                              # watch off
    test = pd.DataFrame({"t": t, "hr_value": hr, "ctx_asleep": 0.0, "spo2_value": 97.0, "spo2_age": 10.0,
                         "app_spo2_base": 97.0})
    hidden = {"t0": 0, "spo2_true": np.full(n * 5, 97.0)}
    d = UserData(1, test, test, pd.DataFrame({"onset_t": [], "severity": []}), hidden)
    p = np.full(n, 0.9)
    blood_p = {k: np.zeros(n) for k in ["p_y_60", "p_sev_moderate", "p_sev_severe", "p_wave"]}
    tl = timeline(d, p, blood_p)
    assert (tl.p[100:200] == 0).all() and (tl.p[:100] == 0.9).all()
    res = simulate(tl, _quiet_cfg(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert not any(500 <= q["t"] < 1000 for q in res.prompts)
    assert (timeline(d, p, blood_p, needs_watch=False).p == 0.9).all()   # implant comparator needs no watch


# ------------------------------------------------------------------ v0.5 --

def _pef_timeline(pef):
    tl = _timeline()
    tl.pef = np.full(len(tl.t), pef)
    tl.p[(tl.t >= 600) & (tl.t < 700)] = 0.6      # high, not a clash
    tl.blood["p_y_60"][:] = 0.9
    return tl


def _no_noise(cfg):
    c = _quiet_cfg(cfg)
    return {**c, "peak_flow": {**c["peak_flow"], "read_cv": 0.0}}


def test_green_peak_flow_means_no_blood_test(cfg):
    res = simulate(_pef_timeline(0.95), _no_noise(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert res.prompts[0]["outcome"] == "green" and res.blood_tests == [] and res.alerts == []


def test_yellow_peak_flow_leads_to_blood_test_and_graded_alert_v06(cfg):
    res = simulate(_pef_timeline(0.65), _v06(_no_noise(cfg)), 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert res.blood_tests and res.alerts[0]["kind"] == "confirmed" and res.alerts[0]["grade"] >= 2


def test_red_peak_flow_alerts_at_once_without_blood(cfg):
    res = simulate(_pef_timeline(0.40), _no_noise(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0))
    a = res.alerts[0]
    assert a["kind"] == "pef" and a["grade"] == 3 and res.blood_tests == []


def test_spo2_at_or_below_92_twice_escalates(cfg):
    tl = _timeline(spo2=91.0)
    tl.spo2_prev = np.full(len(tl.t), 92.0)
    res = simulate(tl, _quiet_cfg(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert res.alerts and res.alerts[0]["kind"] == "spo2" and res.alerts[0]["grade"] == 3
    tl.spo2_prev[:] = 96.0                         # one low reading only: no alert
    assert simulate(tl, _quiet_cfg(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0)).alerts == []


def test_team_rule_needs_two_blocks_and_pauses_hr_after_puff():
    from asthma_ew.features import team_rule
    n = 30
    z = np.r_[np.zeros(10), np.full(20, 3.0)]
    feats = {"hr_z": z, "rr_z": z, "spo2_z": np.zeros(n)}
    out = team_rule(feats, pd.DataFrame({"puff_pause": np.zeros(n)}))
    assert out[:18].sum() == 0 and out[-1] == 1     # needs two 5-min block means above +2
    paused = team_rule(feats, pd.DataFrame({"puff_pause": np.ones(n)}))
    assert paused.sum() == 0


# ------------------------------------------------------------------ v0.6 --

def test_blood_tests_capped_at_one_a_month_v06(cfg):
    c = _v06({**cfg, "blood_test": {**cfg["blood_test"], "failure_rate": 0.0}})
    tl = _timeline()
    tl.p[(tl.t >= 600) & (tl.t < 1400)] = 0.6      # high for hours, blood normal each time
    res = simulate(tl, c, 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert len(res.blood_tests) == 1                # later prompts the same month get no draw


def test_baseline_draw_counts_toward_the_monthly_cap_v06(cfg):
    c = _v06({**cfg, "blood_test": {**cfg["blood_test"], "failure_rate": 0.0}})
    tl = _timeline()
    tl.baseline_draws = np.array([100.0])
    tl.p[(tl.t >= 600) & (tl.t < 700)] = 0.9
    res = simulate(tl, c, 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert res.blood_tests == []


def test_yellow_zone_alerts_from_peak_flow_when_no_blood_test_is_left_v06(cfg):
    c = _v06({**cfg, "blood_test": {**cfg["blood_test"], "failure_rate": 0.0},
              "peak_flow": {**cfg["peak_flow"], "read_cv": 0.0}})
    tl = _pef_timeline(0.65)
    tl.baseline_draws = np.array([100.0])
    res = simulate(tl, c, 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert res.blood_tests == [] and res.alerts[0]["kind"] == "pef" and res.alerts[0]["grade"] == 2


# ---- v0.7: the card predicts a late reaction and never gates an alert ----

def _late_timeline(pef, ratio, calm_n=3):
    tl = _pef_timeline(pef)
    n = len(tl.t)
    tl.blood["s1p_ratio"] = np.full(n, ratio)
    tl.blood["calm_n"] = np.full(n, calm_n)
    return tl


def test_yellow_alerts_first_then_one_card(cfg):
    res = simulate(_late_timeline(0.65, 1.0), _no_noise(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert res.alerts[0]["kind"] == "pef" and res.alerts[0]["grade"] == 2
    assert len(res.blood_tests) == 1 and res.blood_tests[0] >= res.alerts[0]["t"]


def test_normal_s1p_never_cancels_the_alert(cfg):
    res = simulate(_late_timeline(0.65, 1.0), _no_noise(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert res.alerts and res.waves == []


def test_s1p_rise_flags_late_reaction_and_adds_peak_flow_checks(cfg):
    res = simulate(_late_timeline(0.65, 1.6), _no_noise(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert len(res.waves) == 1
    draw = res.blood_tests[0]
    assert draw + 180 in res.pef_checks and draw + 360 in res.pef_checks   # at 3 h and 6 h
    assert any(a["kind"] == "late_check" for a in res.alerts)   # still yellow -> alert


def test_at_most_one_card_per_24_h(cfg):
    tl = _late_timeline(0.65, 1.0)
    tl.p[(tl.t >= 600) & (tl.t < 1400)] = 0.6               # high for hours
    res = simulate(tl, _no_noise(cfg), 0.5, 0.5, 1.0, np.random.default_rng(0))
    assert len(res.blood_tests) == 1


def test_rcv_shrinks_with_more_baseline_draws(cfg):
    from asthma_ew.late import rcv
    assert rcv(cfg, 1) > rcv(cfg, 3) > rcv(cfg, 10) > 0
