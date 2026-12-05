"""v0.7 morning model: one day-ahead risk check per person per day.

At 07:00 the model reads what the app knows by then and predicts a GINA
moderate-or-worse attack starting within the warning window (48 h by default).

Inputs (all from before 07:00, nothing from the day being predicted):
  watch      the v0.6 watch features at 07:00 (overnight change, last-24-h
             physiology, weather/pollen, ...): features.GROUPS["watch"]
  dl_atk_    the person's own attack history as the app logged it: days since
             the last attack, attacks in the past 7 and 30 days
  dl_dq_     daily symptom questions answered on previous days (yesterday and
             the 3-day mean)
  dl_wq_     the latest weekly questionnaire (carried forward)
  dl_pef_    real peak-flow readings on previous days, as % of the best so far
  dl_puff_   real reliever puffs on previous days (smart inhaler)

Training (leave-one-person-out): one LightGBM model per test person, trained
on the other people. "Personal retraining": every 14 days the model is
refitted with the test person's own earlier mornings added at a higher weight,
as the app would do on the phone. Nothing from a later day is ever used.

Alert threshold: chosen on the OTHER people's scores only, as the lowest score
that still catches the target share of their attacks (default 90%). The test
person's attacks never set their own threshold.

Scoring:
  caught       an attack is caught if any morning in the warning window before
               its onset alerted (episode level)
  false alarm  a morning alert with no attack starting in the warning window
  Also scored on worn attacks (watch on for >= 50% of the 24 h before) and on
  attacks with non-peak-flow evidence (so peak-flow features can't grade
  themselves).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import features
from .pipeline import worn

PREFIXES = ("dl_atk_", "dl_dq_", "dl_wq_", "dl_pef_", "dl_puff_")


def mornings(d, hour: int = 7) -> pd.DataFrame:
    """One 07:00 row per day for one person, with time to the next onset."""
    r = d.test
    t = r["t"].to_numpy()
    target = (t // 1440) * 1440 + hour * 60
    pick = r[(t >= target) & (t < target + 5)].copy()
    pick = pick.loc[~(pick["t"] // 1440).duplicated()]
    ons = np.sort(d.episodes["onset_t"].to_numpy(dtype=float))
    tt = pick["t"].to_numpy(dtype=float)
    nxt = np.array([(ons[ons > x].min() - x) if np.any(ons > x) else np.inf for x in tt])
    pick["next_onset_min"] = nxt
    w = worn(r)
    pick["worn24"] = [w[(t >= x - 1440) & (t < x)].mean() if np.any((t >= x - 1440) & (t < x)) else 0.0
                      for x in tt]
    past = [ons[ons < x] for x in tt]
    pick["dl_atk_days_since"] = [(x - p.max()) / 1440 if len(p) else 99.0 for x, p in zip(tt, past)]
    pick["dl_atk_n7"] = [int(((x - p) <= 7 * 1440).sum()) for x, p in zip(tt, past)]
    pick["dl_atk_n30"] = [int(((x - p) <= 30 * 1440).sum()) for x, p in zip(tt, past)]
    pick["user"] = str(d.user_key)
    pick["date"] = (pick["t"] // 1440).astype(int)
    return pick.reset_index(drop=True)


def _lagged(df: pd.DataFrame, cols: list[str], prefix: str, last_day: int, win: int = 3) -> pd.DataFrame:
    """Per user and day d: yesterday's value and the mean of days d-win..d-1."""
    out = []
    for u, g in df.groupby("user"):
        g = g.groupby("date")[cols].mean().reindex(range(0, last_day + 2))
        r = {}
        for c in cols:
            r[f"{prefix}{c}_y"] = g[c].shift(1)
            r[f"{prefix}{c}_{win}d"] = g[c].shift(1).rolling(win, min_periods=1).mean()
        r = pd.DataFrame(r)
        r["user"], r["date"] = u, r.index
        out.append(r)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["user", "date"])


def app_features(days: pd.DataFrame, raw_dir: str | Path) -> pd.DataFrame:
    """Add the app-logged features (questions, peak flow, puffs) from the raw AAMOS files."""
    raw = Path(raw_dir)
    last = int(days["date"].max())
    tb = lambda s: s.astype(str).str.upper().eq("TRUE").astype(float)

    q = pd.read_csv(raw / "anonym_aamos00_dailyquestionnaire.csv")
    q = pd.DataFrame({"user": q["user_key"].astype(str), "date": q["date"],
                      "night": tb(q["daily_night_symp"]), "day": tb(q["daily_day_symp"]),
                      "limit": tb(q["daily_limit_activity"]),
                      "relief": pd.to_numeric(q["daily_relief_inhaler"], errors="coerce"),
                      "prev": pd.to_numeric(q["daily_prev_inhaler"], errors="coerce")})
    days = days.merge(_lagged(q, ["night", "day", "limit", "relief", "prev"], "dl_dq_", last),
                      on=["user", "date"], how="left")

    w = pd.read_csv(raw / "anonym_aamos00_weeklyquestionnaire.csv")
    w["user"] = w["user_key"].astype(str)
    wc = [c for c in w.columns if c.startswith("weekly_")]
    for c in wc:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    wl = []
    for u, g in w.groupby("user"):
        g = g.groupby("date")[wc].mean().reindex(range(0, last + 2)).shift(1).ffill()
        g.columns = ["dl_wq_" + c.replace("weekly_", "") for c in g.columns]
        g["user"], g["date"] = u, g.index
        wl.append(g)
    if wl:
        days = days.merge(pd.concat(wl, ignore_index=True), on=["user", "date"], how="left")

    p = pd.read_csv(raw / "anonym_aamos00_peakflow.csv")
    p["user"] = p["user_key"].astype(str)
    p = p.sort_values(["user", "date", "hour"])
    p["best"] = p.groupby("user")["pef_max"].transform(lambda s: s.cummax())
    p["pct"] = 100 * p["pef_max"] / p["best"]
    pf = p.groupby(["user", "date"]).agg(min=("pct", "min"), mean=("pct", "mean"), n=("pct", "size")).reset_index()
    days = days.merge(_lagged(pf, ["min", "mean", "n"], "dl_pef_", last), on=["user", "date"], how="left")

    s = pd.read_csv(raw / "anonym_aamos00_smartinhaler.csv")
    s["user"] = s["user_key"].astype(str)
    sf = s.groupby(["user", "date"]).size().rename("n").reset_index()
    full = pd.MultiIndex.from_product([sf["user"].unique(), range(0, last + 2)], names=["user", "date"])
    sf = sf.set_index(["user", "date"]).reindex(full, fill_value=0).reset_index()
    days = days.merge(_lagged(sf, ["n"], "dl_puff_", last), on=["user", "date"], how="left")
    return days


def build(data: dict, raw_dir: str | Path, hour: int = 7) -> pd.DataFrame:
    days = pd.concat([mornings(d, hour) for d in data.values()], ignore_index=True)
    return app_features(days, raw_dir)


def columns(days: pd.DataFrame, cfg: dict | None = None) -> list[str]:
    use = tuple((cfg or {}).get("daily", {}).get("app_inputs", [p.rstrip("_").replace("dl_", "") for p in PREFIXES]))
    pre = tuple(f"dl_{u}_" for u in use)
    return features.feature_columns(days, "watch") + [c for c in days.columns if c.startswith(pre)]


def _fit(X, y, w, cfg):
    from lightgbm import LGBMClassifier
    m = cfg["daily"]["model"]
    pos = max(int(y.sum()), 1)
    clf = LGBMClassifier(**m, scale_pos_weight=(len(y) - pos) / pos, verbose=-1, random_state=cfg["seed"])
    return clf.fit(X, y, sample_weight=w)


def predict_lopo(days: pd.DataFrame, cfg: dict, window_h: int, personal: bool = True, log=print) -> pd.DataFrame:
    """Leave-one-person-out scores for every morning (column p)."""
    dc = cfg["daily"]
    cols = columns(days, cfg)
    days = days.copy()
    days["y"] = (days["next_onset_min"] <= window_h * 60).astype(int)
    out = []
    for u in sorted(days["user"].unique()):
        tr, te = days[days["user"] != u], days[days["user"] == u].sort_values("date")
        p = np.empty(len(te))
        if not personal:
            p[:] = _fit(tr[cols], tr["y"].to_numpy(), None, cfg).predict_proba(te[cols])[:, 1]
        else:
            dts = te["date"].to_numpy()
            for start in range(int(dts.min()), int(dts.max()) + 1, dc["retrain_every_days"]):
                m = (dts >= start) & (dts < start + dc["retrain_every_days"])
                if not m.any():
                    continue
                own = te[dts < start]
                X = pd.concat([tr[cols], own[cols]])
                y = np.r_[tr["y"].to_numpy(), own["y"].to_numpy()]
                w = np.r_[np.ones(len(tr)), np.full(len(own), dc["own_weight"])]
                p[m] = _fit(X, y, w, cfg).predict_proba(te[cols][m])[:, 1]
        out.append(te.assign(p=p))
        log(f"  daily {window_h} h: person {u} done")
    return pd.concat(out, ignore_index=True)


def _episode_max(res: pd.DataFrame, onsets: dict, window_h: int) -> pd.DataFrame:
    """For each attack: the highest morning score in the window before it."""
    rows = []
    for u, g in res.groupby("user"):
        t, p = g["t"].to_numpy(), g["p"].to_numpy()
        w24 = g["worn24"].to_numpy()
        for o, nonpef in onsets.get(u, []):
            m = (t < o) & (t >= o - window_h * 60)
            if m.any():
                rows.append({"user": u, "onset_t": o, "pmax": p[m].max(), "non_pef": nonpef,
                             "worn": w24[m][-1] >= 0.5})
    return pd.DataFrame(rows)


def threshold_for(res_other: pd.DataFrame, onsets: dict, window_h: int, target: float) -> float:
    ep = _episode_max(res_other, onsets, window_h)
    return float(np.quantile(ep["pmax"], 1 - target)) if len(ep) else 0.5


def evaluate(res: pd.DataFrame, data: dict, cfg: dict, window_h: int, target: float) -> dict:
    """Per-person thresholds set on the other people; pooled scores."""
    onsets = {}
    for d in data.values():
        e = d.episodes
        nonpef = e["non_pef_evidence"].to_numpy(bool) if "non_pef_evidence" in e else np.ones(len(e), bool)
        onsets[str(d.user_key)] = list(zip(e["onset_t"].to_numpy(float), nonpef))
    alerts, eps = [], []
    for u, g in res.groupby("user"):
        thr = threshold_for(res[res["user"] != u], onsets, window_h, target)
        g = g.assign(alert=g["p"] >= thr)
        alerts.append(g)
        e = _episode_max(g, onsets, window_h)
        if len(e):
            eps.append(e.assign(caught=e["pmax"] >= thr))
    a, e = pd.concat(alerts), pd.concat(eps)
    weeks = len(a) / 7
    fa = (a["alert"] & (a["next_onset_min"] > window_h * 60)).sum()
    from sklearn.metrics import roc_auc_score
    y = (a["next_onset_min"] <= window_h * 60).astype(int)
    return {
        "window_h": window_h, "target": target, "attacks": len(e),
        "caught": e["caught"].mean(),
        "caught_worn": e.loc[e["worn"], "caught"].mean(),
        "caught_non_pef": e.loc[e["non_pef"], "caught"].mean(),
        "false_alarms_per_week": fa / weeks,
        "alert_mornings_share": a["alert"].mean(),
        "auroc": roc_auc_score(y, a["p"]) if y.nunique() == 2 else np.nan,
        "people": a["user"].nunique(), "mornings": len(a),
    }


def run(data: dict, cfg: dict, raw_dir: str | Path, log=print) -> pd.DataFrame:
    dc = cfg["daily"]
    days = build(data, raw_dir, dc["hour"])
    rows = []
    for wh in dc["windows_h"]:
        res = predict_lopo(days, cfg, wh, personal=dc["personal"], log=log)
        for tgt in dc["catch_targets"]:
            r = evaluate(res, data, cfg, wh, tgt)
            rows.append(r)
            log(f"daily {wh} h, target {tgt:.0%}: caught {r['caught']:.0%}, "
                f"{r['false_alarms_per_week']:.1f} false alarms/week")
    return pd.DataFrame(rows)
