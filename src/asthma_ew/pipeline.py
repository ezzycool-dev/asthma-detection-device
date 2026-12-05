"""Glue code: build every person's data, then leave-one-person-out testing of
the whole system (watch model -> prompt -> blood test -> blood model -> alert).

For each test person:
  1. Split the other people into a FIT group (trains the models) and a
     CALIBRATION group (~20%, tunes the thresholds). The test person is used
     for nothing but scoring.
  2. Train the watch model, the blood model and the comparators on FIT.
  3. Tune thresholds by simulating the app on CALIBRATION people:
       high-risk threshold  -> lowest one with <= 1 non-attack prompt per day
       confirm threshold    -> lowest one with <= 1 false attack alert per week
  4. Simulate the app on the test person and score it event by event.

Systems compared (same people, same attacks). v0.5 follows the team report's
flow: watch risk -> peak-flow (PEF) check -> blood test only in the yellow zone.
  Watch + PEF + blood test                the v0.5 design (also at 60/80/40% answer rates)
  GRU watch + PEF + blood test            the GRU (gru.py) in place of LightGBM
  Team rule + PEF + blood test            the report's fixed z-score rule as the trigger
  Watch + PEF (no blood test)             what the blood test adds
  Watch + blood test (v0.4 flow, no PEF)  what the PEF gate costs or saves
  Watch only / GRU watch only / Team rule alone   alerting straight from the trigger
  2-of-3 rule (HR, RR)                    the team's original rule, alerting directly
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import baseline, blood, dataset, features, labels, synthetic
from .app import Timeline, score, simulate
from .data import load_tables, load_watch, minute_grid
from .evaluate import minute_metrics
from .explain import why_now
from .gru import WatchGRU, torch as _torch
from .models import LIKELIHOOD_HEADS, TreeModel
from .rules import RULE_THRESHOLD, two_of_three_score


@dataclass
class UserData:
    user_key: int
    train: pd.DataFrame
    test: pd.DataFrame
    episodes: pd.DataFrame
    hidden: dict
    calm: dict = field(default_factory=dict)       # answer rate -> calm tests
    events: dict = field(default_factory=dict)     # "main" / "lod" -> blood training events
    profile: dict = field(default_factory=dict)


RELIEVERS = ("VENTOLIN", "Salamol", "Salbutamol Teva")   # salbutamol inhalers in the AAMOS log


def reliever_pause(tables: dict, uid: int, t: np.ndarray, cfg: dict) -> np.ndarray:
    """1 in the 30 min after a reliever puff. The log only gives the hour, so the
    pause covers that whole hour plus 30 min."""
    inh = tables.get("inhaler")
    out = np.zeros(len(t), dtype="int8")
    if inh is None or inh.empty:
        return out
    u = inh[(inh["user_key"] == uid) & inh["name"].isin(RELIEVERS)]
    starts = np.unique(u["date"].astype(int).to_numpy() * 1440 + u["hour"].astype(int).to_numpy() * 60)
    span = 60 + cfg["peak_flow"]["reliever_pause_min"]
    for s0 in starts:
        out[(t >= s0) & (t < s0 + span)] = 1
    return out


def answer_rates(cfg: dict) -> list[float]:
    a = cfg["adherence"]
    return [a["answer_rate"], *a["scenarios"]]


def prepare(cfg: dict, raw_dir: str, users: list[int] | None = None, log=print) -> dict[int, UserData]:
    """Labels, synthetic signals, baselines, features, calm tests and blood training events per person."""
    tables = load_tables(raw_dir)
    watch = load_watch(raw_dir)
    evidence = labels.daily_evidence(tables, cfg)
    episodes = labels.build_episodes(evidence, cfg)
    patients = tables["patient"].set_index("user_key")
    pef_best = labels.personal_best_pef(tables.get("peakflow", pd.DataFrame(columns=["user_key", "date", "pef_max"])), tables["patient"])
    f = cfg["features"]
    lod = cfg["blood_test"]["histamine_lod_stress_ng_ml"]

    out = {}
    for uid in sorted(watch["user_key"].unique()):
        if users and uid not in users:
            continue
        rng = np.random.default_rng([cfg["seed"], int(uid)])
        grid = minute_grid(watch[watch["user_key"] == uid])
        eps = episodes[(episodes["user_key"] == uid) & (episodes["onset_t"].between(grid["t"].min(), grid["t"].max()))]
        grid, prof = synthetic.generate(grid, eps, cfg, rng)
        grid["puff_pause"] = reliever_pause(tables, uid, grid["t"].to_numpy(), cfg)
        bases = [("state", baseline.compute(grid, eps, f["watch_signals"], cfg, key="state")),
                 ("is_night", baseline.compute(grid, eps, ["spo2", *f["continuous_signals"]], cfg, key="is_night"))]
        prof_feats = features.profile_features(patients.loc[uid]) if uid in patients.index else {}
        feats = features.build(grid, bases, cfg, prof_feats)
        if cfg["features"].get("environment", True) and "environment" in tables:
            env = tables["environment"]
            ef = features.env_features(env[env["user_key"] == uid], feats["t"].to_numpy())
            if ef:
                feats = pd.concat([feats, pd.DataFrame(ef, index=feats.index)], axis=1)
        if "peakflow" in tables:
            pk = tables["peakflow"]
            pf_f = features.pef_features(pk[pk["user_key"] == uid], float(pef_best.get(uid, np.nan)), feats["t"].to_numpy())
            if pf_f:
                feats = pd.concat([feats, pd.DataFrame(pf_f, index=feats.index)], axis=1)
        rows = dataset.add_targets(feats, eps, cfg)
        hidden = {
            "t0": int(grid["t"].iloc[0]),
            "hist_true": grid["hist_true"].to_numpy(), "s1p_true": grid["s1p_true"].to_numpy(),
            "spo2_true": grid["spo2_true"].to_numpy(), "asleep": grid["asleep"].to_numpy(),
            "pef_true": grid["pef_true"].to_numpy(),
            "exercise_recent": feats["app_exercise_recent"].to_numpy(),
        }
        d = UserData(uid, dataset.sample(rows, cfg, True), dataset.sample(rows, cfg, False), eps, hidden, profile=prof)
        for a in answer_rates(cfg):
            d.calm[a] = blood.calm_tests(hidden, eps, cfg, np.random.default_rng([cfg["seed"], int(uid), int(a * 100)]), a)
        main_calm = d.calm[cfg["adherence"]["answer_rate"]]
        for key, lv in [("main", None), ("lod", lod)]:
            d.events[key] = blood.training_events(d.test, hidden, eps, main_calm, cfg,
                                                  np.random.default_rng([cfg["seed"], int(uid), 99]), lv)
        out[uid] = d
        log(f"  user {uid}: {len(eps)} episodes, {len(d.train):,} watch rows, "
            f"{len(d.events['main']):,} blood examples, {len(main_calm)} calm tests")
    return out


# ------------------------------------------------------------------ timelines --

def blood_predictions(model: TreeModel, d: UserData, cfg: dict, answer_rate: float, lod: float | None) -> dict:
    """Blood-model outputs if a test were started at each 5-min check."""
    t = d.test["t"].to_numpy(dtype=float)
    rng = np.random.default_rng([cfg["seed"], int(d.user_key), int(answer_rate * 100), 7])
    h, s = blood.measure(d.hidden, t, cfg, rng)
    frame = blood.blood_frame(d.test, h, s, blood.calm_baseline(d.calm[answer_rate], t, cfg), lod)
    pred = model.predict(frame)
    out = {c: pred[c].to_numpy() for c in pred.columns}
    out["s1p_ratio"] = frame["blood_s1p_ratio"].to_numpy(dtype=float)   # v0.7: late-response rule (late.py)
    out["calm_n"] = frame["blood_calm_n"].to_numpy(dtype=float)
    return out


def worn(df: pd.DataFrame) -> np.ndarray:
    """True where the watch is on and giving heart rate (design: no data -> no prompt)."""
    return df["hr_value"].notna().to_numpy()


def timeline(d: UserData, p: np.ndarray, blood_p: dict | None, needs_watch: bool = True,
             answer: float = 0.7) -> Timeline:
    """App inputs for one person. When the watch is off the risk is treated as missing (no
    prompt, no urgent alert), as in the design's "worn and signal good?" check."""
    r = d.test
    idx = (r["t"].to_numpy() - d.hidden["t0"]).astype(int)
    p = np.asarray(p, dtype=float)
    if needs_watch:
        p = np.where(worn(r), p, 0.0)
    return Timeline(
        t=r["t"].to_numpy(dtype=float), p=p, asleep=r["ctx_asleep"].to_numpy(),
        spo2_value=r["spo2_value"].to_numpy(dtype=float), spo2_age=r["spo2_age"].fillna(np.inf).to_numpy(dtype=float),
        spo2_base=r["app_spo2_base"].to_numpy(dtype=float), spo2_true=d.hidden["spo2_true"][idx],
        spo2_prev=((r["spo2_value"] - r["spo2_change"]).to_numpy(dtype=float) if "spo2_change" in r else None),
        pef=d.hidden["pef_true"][idx] if "pef_true" in d.hidden else None,
        blood=blood_p or {},
        baseline_draws=(d.calm[answer]["t"].to_numpy(dtype=float) if answer in d.calm else None),
    )


def run_person(tl: Timeline, d: UserData, cfg: dict, thr: tuple, answer: float, mode: str, tag: int) -> dict:
    rng = np.random.default_rng([cfg["seed"], int(d.user_key), tag])
    res = simulate(tl, cfg, thr[0], thr[1], answer, rng, mode)
    eps = d.episodes.sort_values("onset_t")
    ons = eps["onset_t"].to_numpy(dtype=float)
    return score(res, tl.t, ons, eps["severity"].to_numpy(), cfg, worn_attacks(d, ons, cfg))


def worn_attacks(d: UserData, onsets: np.ndarray, cfg: dict) -> np.ndarray:
    """Attacks with the watch on for at least half of the 24 h before them."""
    t, w = d.test["t"].to_numpy(), worn(d.test)
    share = cfg["alerts"].get("worn_share_for_worn_attack", 0.5)
    out = []
    for o in onsets:
        m = (t >= o - 1440) & (t < o)
        out.append(bool(m.any() and w[m].mean() >= share))
    return np.array(out, dtype=bool)


def _rate(scores: list[dict], num: str, per_days: float) -> float:
    days = sum(s["days"] for s in scores)
    return sum(s[num] for s in scores) / days * per_days if days else np.nan


def limit_name(lim: dict) -> str:
    return f"{lim['non_attack_prompts_per_day']:g} prompt/day, {lim['false_attack_alerts_per_week']:g} false alert/week"


def tune(calib: list[tuple[Timeline, UserData]], cfg: dict, mode: str, lim: dict,
         fixed_high: float | None = None) -> tuple[float, float]:
    """Pick (high-risk threshold, confirm threshold) on calibration people for alarm limits `lim`.
    `fixed_high`: a fixed rule (the team rule) - only the blood confirm threshold is tuned."""
    answer = cfg["adherence"]["answer_rate"]
    all_p = np.concatenate([tl.p for tl, _ in calib])

    def run(th):
        return [run_person(tl, d, cfg, th, answer, mode, 1) for tl, d in calib]

    if fixed_high is not None:
        if mode in ("watch_only", "pef_only"):
            return fixed_high, np.inf
        rise = fixed_high * cfg["alerts"]["rising_fraction"]
        pc = np.concatenate([tl.blood["p_y_60"][tl.p >= rise] for tl, _ in calib])
        cands = np.unique(np.quantile(pc, np.linspace(0.0, 0.999, 30))) if len(pc) else np.array([0.5])
        for c in cands:
            if _rate(run((fixed_high, c)), "false_alerts", 7) <= lim["false_attack_alerts_per_week"]:
                return fixed_high, float(c)
        return fixed_high, float(cands[-1]) + 1e-9

    if mode == "watch_only":
        for q in np.unique(np.quantile(all_p, np.linspace(0.8, 0.99999, 40))):
            if _rate(run((q, np.inf)), "false_alerts", 7) <= lim["false_attack_alerts_per_week"]:
                return float(q), np.inf
        return float(all_p.max()) + 1e-9, np.inf

    high = float(np.quantile(all_p, 0.99999))
    for q in np.unique(np.quantile(all_p, np.linspace(0.8, 0.99999, 30))):
        if _rate(run((q, 0.5)), "non_attack_prompts", 1) <= lim["non_attack_prompts_per_day"]:
            high = float(q)
            break
    if mode == "pef_only":
        return high, np.inf
    rise = high * cfg["alerts"]["rising_fraction"]
    pc = np.concatenate([tl.blood["p_y_60"][tl.p >= rise] for tl, _ in calib])
    cands = np.unique(np.quantile(pc, np.linspace(0.0, 0.999, 30))) if len(pc) else np.array([0.5])
    for c in cands:
        if _rate(run((high, c)), "false_alerts", 7) <= lim["false_attack_alerts_per_week"]:
            return high, float(c)
    return high, float(cands[-1]) + 1e-9


# ----------------------------------------------------------------------- LOPO --

def run_lopo(cfg: dict, data: dict[int, UserData], log=print) -> dict:
    users = sorted(data)
    first = data[users[0]].train
    cols = {g: features.feature_columns(first, g) for g in ("watch", "hr", "continuous")}
    head = cfg["alerts"]["risk_head"]
    main_a = cfg["adherence"]["answer_rate"]
    lod = cfg["blood_test"]["histamine_lod_stress_ng_ml"]
    rng = np.random.default_rng(cfg["seed"])
    scores, watch_preds, blood_preds, thresholds = [], [], [], []
    example = None

    for i, u in enumerate(users, 1):
        others = [v for v in users if v != u]
        n_cal = max(2, int(round(len(others) * cfg["alerts"]["calibration_share"])))
        calib = [int(v) for v in rng.choice(others, size=n_cal, replace=False)]
        fit = [v for v in others if v not in calib]
        train = pd.concat([data[v].train for v in fit], ignore_index=True)
        train_worn = train[worn(train)]          # watch models learn only from minutes the watch was on

        m_watch = TreeModel(cfg, cols["watch"], heads=LIKELIHOOD_HEADS).fit(train_worn)
        m_hr = TreeModel(cfg, cols["hr"], heads=[head]).fit(train_worn)
        m_cont = TreeModel(cfg, cols["continuous"], heads=[head]).fit(train)  # implant works without the watch
        use_gru = cfg.get("gru", {}).get("enabled", False) and _torch is not None
        m_gru = WatchGRU(cfg).fit([data[v].test for v in fit]) if use_gru else None
        del train
        b_cols = blood.blood_columns(data[fit[0]].events["main"], cols["watch"])
        m_blood = {k: TreeModel(cfg, b_cols, heads=blood.BLOOD_HEADS).fit(
            pd.concat([data[v].events[k] for v in fit], ignore_index=True)) for k in ("main", "lod")}

        def preds(v):
            r = data[v].test
            return {"watch": m_watch.predict(r), "hr": m_hr.predict(r)[f"p_{head}"].to_numpy(),
                    "cont": m_cont.predict(r)[f"p_{head}"].to_numpy(),
                    "rule": two_of_three_score(r, cfg["features"]["watch_signals"]),
                    "gru": m_gru.predict(r)[f"p_{head}"].to_numpy() if m_gru else None}

        pc = {v: preds(v) for v in calib + [u]}
        bp = {v: blood_predictions(m_blood["main"], data[v], cfg, main_a, None) for v in calib + [u]}
        bp_lod = {v: blood_predictions(m_blood["lod"], data[v], cfg, main_a, lod) for v in calib + [u]}

        def watch_p(v):
            return pc[v]["watch"][f"p_{head}"].to_numpy()

        def team(v):
            return data[v].test["app_team_rule"].to_numpy(dtype=float)

        MAIN = "Watch + PEF + blood test"
        systems = {   # name: (risk score, blood outputs, app mode, fixed high threshold or None)
            MAIN: (watch_p, bp, "system", None),
            **({"GRU watch + PEF + blood test": (lambda v: pc[v]["gru"], bp, "system", None)} if m_gru else {}),
            "Team rule + PEF + blood test": (team, bp, "system", 0.5),
            "Watch + PEF (no blood test)": (watch_p, bp, "pef_only", None),
            "Watch + blood test (v0.4 flow, no PEF)": (watch_p, bp, "blood_only", None),
            "Watch only (no PEF, no blood test)": (watch_p, None, "watch_only", None),
            **({"GRU watch only (no PEF, no blood test)": (lambda v: pc[v]["gru"], None, "watch_only", None)}
               if m_gru else {}),
            "Team rule alone (no PEF, no blood test)": (team, None, "watch_only", 0.5),
        }
        looser_ok = {MAIN, "GRU watch + PEF + blood test", "Watch + PEF (no blood test)"}
        fold_thr = {"user": int(u)}
        main_lim = cfg["alerts"]["limits"]
        for lim in [main_lim, *cfg["alerts"].get("looser_limits", [])]:
            lname = limit_name(lim)
            for name, (pf, bmap, mode, fixed) in systems.items():
                if lim is not main_lim and name not in looser_ok:
                    continue
                cal = [(timeline(data[v], pf(v), bmap[v] if bmap else None), data[v]) for v in calib]
                thr = tune(cal, cfg, mode, lim, fixed)
                fold_thr[f"{name} | {lname}"] = thr
                tl = timeline(data[u], pf(u), bmap[u] if bmap else None)
                scores.append({"system": name, "limits": lname, "answer_rate": main_a, "user": int(u),
                               **run_person(tl, data[u], cfg, thr, main_a, mode, 2)})
                if name == MAIN and lim is main_lim:
                    for a in cfg["adherence"]["scenarios"]:
                        tla = timeline(data[u], pf(u), blood_predictions(m_blood["main"], data[u], cfg, a, None))
                        scores.append({"system": name, "limits": lname, "answer_rate": a, "user": int(u),
                                       **run_person(tla, data[u], cfg, thr, a, mode, 2)})
        rule_tl = timeline(data[u], pc[u]["rule"], None)
        scores.append({"system": "2-of-3 rule (HR, RR)", "limits": "fixed rule", "answer_rate": main_a,
                       "user": int(u),
                       **run_person(rule_tl, data[u], cfg, (RULE_THRESHOLD, np.inf), main_a, "watch_only", 2)})
        thresholds.append(fold_thr)

        r = data[u].test
        wp = r[["user_key", "t", *LIKELIHOOD_HEADS]].copy().join(pc[u]["watch"])
        wp["hr_p"], wp["cont_p"], wp["rule"] = pc[u]["hr"], pc[u]["cont"], pc[u]["rule"]
        wp["worn"] = worn(r)
        wp["team_rule"] = r["app_team_rule"].to_numpy()
        if m_gru:
            wp["gru_p"] = pc[u]["gru"]
        watch_preds.append(wp)
        ev = data[u].events["main"]
        blood_preds.append(ev[["user_key", "t", *blood.BLOOD_HEADS, "y_360"]].copy().join(m_blood["main"].predict(ev)))

        if example is None and r[head].sum() > 0:
            j = wp.loc[r[head] == 1, f"p_{head}"].idxmax()
            contrib = m_watch.contributions(r.loc[[j]], head).iloc[0]
            example = {"user": int(u), "minutes_before_onset": float(r.loc[j, "time_to_onset"]),
                       "p": float(wp.loc[j, f"p_{head}"]), "reasons": why_now(contrib, r.loc[j])}
        main = [s for s in scores if s["user"] == u and s["system"] == MAIN
                and s["answer_rate"] == main_a and s["limits"] == limit_name(main_lim)][0]
        log(f"  fold {i}/{len(users)} (test user {u}): {main['caught']}/{main['n_attacks']} attacks caught ({main['caught_worn']}/{main['n_worn_attacks']} worn), "
            f"{main['false_alerts']} false alerts, {main['prompts']} prompts in {main['days']:.0f} days")

    return {"scores": scores, "watch_preds": pd.concat(watch_preds, ignore_index=True),
            "blood_preds": pd.concat(blood_preds, ignore_index=True), "thresholds": thresholds, "example": example}


# -------------------------------------------------------------------- summary --

def _system_row(group: list[dict]) -> dict:
    n = sum(s["n_attacks"] for s in group)
    leads = [x for s in group for x in s["leads"]]
    grades = [g for s in group for g in s["grades"]]
    sev_true = [g for g in grades if g[0] == 3]
    prompted = sum(s["tests_taken"] + s["tests_missed"] for s in group)
    return {
        "attacks": n,
        "caught": sum(s["caught"] for s in group) / n if n else np.nan,
        "caught_worn": (sum(s["caught_worn"] for s in group) / nw) if (nw := sum(s["n_worn_attacks"] for s in group)) else np.nan,
        "worn_attacks": sum(s["n_worn_attacks"] for s in group),
        "caught_1h": sum(s["caught_1h"] for s in group) / n if n else np.nan,
        "lead_ok": sum(s["lead_ok"] for s in group) / n if n else np.nan,
        "median_lead_min": float(np.median(leads)) if leads else np.nan,
        "false_alerts_per_week": _rate(group, "false_alerts", 7),
        "prompts_per_day": _rate(group, "prompts", 1),
        "non_attack_prompts_per_day": _rate(group, "non_attack_prompts", 1),
        "tests_missed_share": sum(s["tests_missed"] for s in group) / prompted if prompted else np.nan,
        "device_failures": sum(s["device_failures"] for s in group),
        "second_wave_warnings_per_week": _rate(group, "second_wave_warnings", 7),
        "grade_exact": float(np.mean([a == b for a, b in grades])) if grades else np.nan,
        "grade_under": float(np.mean([b < a for a, b in grades])) if grades else np.nan,
        "severe_flagged_severe": float(np.mean([b == 3 for _, b in sev_true])) if sev_true else np.nan,
        "first_alert_confirmed": sum(s["first_alert_kind"]["confirmed"] for s in group),
        "first_alert_urgent": sum(s["first_alert_kind"]["urgent"] for s in group),
        "first_alert_pef": sum(s["first_alert_kind"].get("pef", 0) for s in group),
        "first_alert_spo2": sum(s["first_alert_kind"].get("spo2", 0) for s in group),
        "blood_tests_per_year": _rate(group, "blood_tests", 365),
        "pef_checks_per_day": _rate(group, "pef_checks", 1),
    }


def summarize(cfg: dict, data: dict[int, UserData], res: dict) -> dict:
    sc = res["scores"]
    systems = []
    for key in dict.fromkeys((s["system"], s["limits"], s["answer_rate"]) for s in sc):
        group = [s for s in sc if (s["system"], s["limits"], s["answer_rate"]) == key]
        systems.append({"system": key[0], "limits": key[1], "answer_rate": key[2], **_system_row(group)})

    wp = res["watch_preds"]
    head = cfg["alerts"]["risk_head"]
    wp = wp[wp["worn"]] if "worn" in wp else wp        # watch models are scored while the watch is on
    model_level = [{"model": "Watch model", "output": h, **minute_metrics(wp[h], wp[f"p_{h}"])} for h in LIKELIHOOD_HEADS]
    model_level += [
        {"model": "HR-only watch model", "output": head, **minute_metrics(wp[head], wp["hr_p"])},
        {"model": "Continuous biomarkers (v0.1)", "output": head, **minute_metrics(wp[head], wp["cont_p"])},
        {"model": "2-of-3 rule", "output": head, **minute_metrics(wp[head], wp["rule"])},
        {"model": "Team fixed rule", "output": head, **minute_metrics(wp[head], wp["team_rule"])},
    ]
    if "gru_p" in wp:
        model_level.append({"model": "GRU watch model", "output": head, **minute_metrics(wp[head], wp["gru_p"])})
    bpd = res["blood_preds"]
    for h in blood.BLOOD_HEADS:
        sub = bpd[bpd["y_360"] == 1] if h.startswith("sev_") else bpd
        model_level.append({"model": "Blood model", "output": h, **minute_metrics(sub[h], sub[f"p_{h}"])})
    per_user = [minute_metrics(g[head], g[f"p_{head}"])["auroc"] for _, g in wp.groupby("user_key")]
    per_user_gru = ([minute_metrics(g[head], g["gru_p"])["auroc"] for _, g in wp.groupby("user_key")]
                    if "gru_p" in wp else [])
    kinds = [k for d in data.values() for k in d.profile.get("episode_kind", [])]
    worn = []
    for d in data.values():
        r = d.test
        for o in d.episodes["onset_t"]:
            last_hour = r.loc[(r["t"] >= o - 60) & (r["t"] < o), "hr_q"]
            worn.append(bool(len(last_hour)) and float(last_hour.mean()) >= 0.5)
    return {"systems": systems, "main_limits": limit_name(cfg["alerts"]["limits"]), "model_level": model_level, "per_user_auroc": per_user, "per_user_auroc_gru": per_user_gru,
            "n_users": len(data), "n_episodes": int(sum(len(d.episodes) for d in data.values())),
            "late_share": float(np.mean([k == "late" for k in kinds])) if kinds else np.nan,
            "baseline_draws_per_year": float(
                sum(len(d.calm[cfg["adherence"]["answer_rate"]]) for d in data.values())
                / max(sum(len(d.hidden["hist_true"]) for d in data.values()) / 1440, 1) * 365),
            "watch_worn_last_hour_share": float(np.mean(worn)) if worn else np.nan,
            "thresholds": res["thresholds"], "example_explanation": res["example"]}
