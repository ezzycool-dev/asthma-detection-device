"""Figures for the write-up (run after run_pipeline.py).

    python scripts/make_figures.py                       # uses outputs/ (+ outputs_no_night/ if present)
    python scripts/make_figures.py --user 514            # pick the person for the timeline

Writes to outputs/figures/:
  fig1_prompts_vs_caught.png   attacks caught vs test prompts per day, per system
  fig2_attack_timeline.png     one attack, step by step: watch -> prompt -> test -> alert
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asthma_ew import blood, features  # noqa: E402
from asthma_ew.app import simulate  # noqa: E402
from asthma_ew.config import load_config  # noqa: E402
from asthma_ew.models import LIKELIHOOD_HEADS, TreeModel  # noqa: E402
from asthma_ew.pipeline import blood_predictions, prepare, timeline, tune, worn  # noqa: E402

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GRAY, ORANGE, RED, GREEN = "#2f6fb0", "#9aa5b1", "#d0743c", "#c0392b", "#5a9a2c"
NOTE = ("Semi-synthetic data: real AAMOS-00 heart rate, wear time and attack timing; synthetic breathing rate, "
        "SpO2, histamine, S1P; simulated responses (70% of prompts answered).")


def fig_prompts_vs_caught(runs: dict[str, dict], path: Path) -> None:
    """Left: caught vs prompts/day (blood-test systems). Right: caught vs false alerts (all systems)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4))
    lines = [  # (run, system, color, linestyle, marker, label)
        ("with overnight", "Watch + blood test", BLUE, "-", "o", "LightGBM watch + blood test, with overnight signal"),
        ("no overnight", "Watch + blood test", BLUE, "--", "s", "LightGBM watch + blood test, no overnight signal"),
        ("with overnight", "HR-only watch + blood test", GRAY, "-", "D", "HR-only watch + blood test"),
        ("with overnight", "GRU watch + blood test", GREEN, "-", "P", "GRU (neural network) watch + blood test"),
        ("with overnight", "Watch only (no blood test)", ORANGE, "-", "^", "Watch only, no blood test"),
        ("with overnight", "Continuous biomarkers (v0.1 design)", "#555555", ":", "v", "Continuous implant (v0.1)"),
    ]
    for run_name, system, color, ls, marker, label in lines:
        if run_name not in runs:
            continue
        df = pd.DataFrame(runs[run_name]["systems"])
        d = df[(df["system"] == system) & (df["answer_rate"] == 0.7) & (df["limits"] != "fixed rule")]
        if "limit" in system:
            continue
        d = d.sort_values("false_alerts_per_week")
        if d["prompts_per_day"].max() > 0:
            dd = d.sort_values("prompts_per_day")
            a1.plot(dd["prompts_per_day"], 100 * dd["caught_6h"], ls=ls, marker=marker, color=color, lw=2, label=label)
            for _, r in dd.iterrows():
                a1.annotate(f"{100 * r['caught_6h']:.0f}%", (r["prompts_per_day"], 100 * r["caught_6h"]),
                            textcoords="offset points", xytext=(5, -13), fontsize=8.5, color=color)
        a2.plot(d["false_alerts_per_week"] / 7, 100 * d["caught_6h"], ls=ls, marker=marker, color=color, lw=2,
                label=label)
    a1.set_xlabel("Test prompts per day (average)")
    a1.set_ylabel("Attacks caught (alert in 6 h before onset), %")
    a1.set_title("Catch rate rises up to ~3 prompts/day; the GRU catches more", fontsize=12)
    a1.legend(frameon=False, fontsize=9, loc="lower right")
    a1.set_ylim(0, 45)
    a2.set_xlabel("False attack alerts per day")
    a2.set_ylabel("Attacks caught, %")
    a2.set_title("Same results against false alarms (all designs)", fontsize=12)
    a2.legend(frameon=False, fontsize=9, loc="upper left")
    a2.set_ylim(0, 100)
    fig.text(0.01, 0.01, NOTE + " Points: team limits, then 3, 4, 5 non-attack prompts/day.", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _fold(cfg: dict, data: dict, user: int):
    """Rebuild the leave-one-person-out fold for `user` exactly as run_lopo does."""
    users = sorted(data)
    rng = np.random.default_rng(cfg["seed"])
    for u in users:
        others = [v for v in users if v != u]
        n_cal = max(2, int(round(len(others) * cfg["alerts"]["calibration_share"])))
        calib = [int(v) for v in rng.choice(others, size=n_cal, replace=False)]
        if u == user:
            return calib, [v for v in others if v not in calib]
    raise ValueError(user)


def fig_attack_timeline(cfg: dict, data: dict, user: int, limits: dict, path: Path) -> str:
    calib, fit = _fold(cfg, data, user)
    first = data[fit[0]].train
    cols = features.feature_columns(first, "watch")
    train = pd.concat([data[v].train for v in fit], ignore_index=True)
    train = train[worn(train)]
    m_watch = TreeModel(cfg, cols, heads=LIKELIHOOD_HEADS).fit(train)
    b_cols = blood.blood_columns(data[fit[0]].events["main"], cols)
    m_blood = TreeModel(cfg, b_cols, heads=blood.BLOOD_HEADS).fit(
        pd.concat([data[v].events["main"] for v in fit], ignore_index=True))
    a = cfg["adherence"]["answer_rate"]
    head = cfg["alerts"]["risk_head"]

    def tl(v):
        return timeline(data[v], m_watch.predict(data[v].test)[f"p_{head}"].to_numpy(),
                        blood_predictions(m_blood, data[v], cfg, a, None))

    thr = tune([(tl(v), data[v]) for v in calib], cfg, "system", limits)
    t_u = tl(user)
    res = simulate(t_u, cfg, thr[0], thr[1], a, np.random.default_rng([cfg["seed"], int(user), 2]))
    eps = data[user].episodes.sort_values("onset_t")
    alerts = [x for x in res.alerts if x["kind"] in ("confirmed", "urgent")]
    pick = None
    r_all = data[user].test
    for _, e in eps.iterrows():
        o = float(e["onset_t"])
        hits = [x for x in alerts if o - 360 <= x["t"] < o - cfg["alerts"]["lead_time_target_min"]]
        before = r_all[(r_all["t"] >= o - 180) & (r_all["t"] < o)]
        if hits and len(before) and worn(before).mean() > 0.8:
            pick, first_alert = e, min(hits, key=lambda x: x["t"])
            break
    if pick is None:
        return f"no caught attack for user {user}"
    o = float(pick["onset_t"])
    lo, hi = min(first_alert["t"], o) - 300, o + 60
    r = data[user].test
    w = (r["t"] >= lo) & (r["t"] <= hi)
    x = (r.loc[w, "t"] - o) / 60
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1, 1]})
    ax = axes[0]
    ax.plot(x, r.loc[w, "hr_value"], color=RED, lw=1.2, label="Heart rate (bpm)")
    ax2 = ax.twinx()
    ax2.plot(x, r.loc[w, "rr_value"], color=BLUE, lw=1.2, label="Breathing rate (/min)")
    ax2.spines["top"].set_visible(False)
    sp = r.loc[w & r["spo2_age"].eq(0), ["t", "spo2_value"]]
    ax.set_ylabel("HR (bpm)", color=RED)
    ax2.set_ylabel("RR (/min)", color=BLUE)
    ax.set_title(f"1. Watch: heart rate and breathing rate (SpO2 readings: {len(sp)} in this window)", fontsize=11,
                 loc="left")
    ax = axes[1]
    tw = (t_u.t >= lo) & (t_u.t <= hi)
    ax.plot((t_u.t[tw] - o) / 60, t_u.p[tw], color="#333", lw=1.5)
    ax.axhline(thr[0], color=RED, ls="--", lw=1)
    ax.axhline(thr[0] * cfg["alerts"]["rising_fraction"], color=ORANGE, ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_ylim(max(1e-4, t_u.p[tw][t_u.p[tw] > 0].min() * 0.8) if (t_u.p[tw] > 0).any() else 1e-4, 1)
    ax.text(x.min(), thr[0] * 1.15, " high: prompt a test", color=RED, fontsize=9, va="bottom")
    ax.text(x.min(), thr[0] * cfg["alerts"]["rising_fraction"] * 0.85, " rising: SpO2 check", color=ORANGE,
            fontsize=9, va="top")
    ax.set_ylabel("Risk within 1 h (log)")
    ax.set_title("2. Watch model risk and tiers", fontsize=11, loc="left")
    ax = axes[2]
    ax.set_ylim(0, 4)
    ax.set_yticks([])
    marks = {"missed": (GRAY, "x", "Prompt missed"), "normal": (GREEN, "o", "Test: normal"),
             "high": (RED, "o", "Test: high"), "device_failure": (GRAY, "s", "Device failure"),
             "ok": (BLUE, "o", "Second test"), "late": (GRAY, "o", "Test after onset")}
    shown = set()
    for q in res.prompts:
        if lo <= q["t"] <= hi:
            c, mk, lab = marks.get(q["outcome"], (GRAY, "o", q["outcome"]))
            ax.scatter((q["t"] - o) / 60, 2.6, color=c, marker=mk, s=70, label=None if lab in shown else lab, zorder=3)
            shown.add(lab)
    for al in res.alerts:
        if lo <= al["t"] <= hi and al["kind"] != "late":
            ax.scatter((al["t"] - o) / 60, 1.2, color=RED, marker="v", s=120, zorder=3,
                       label=None if "Attack alert" in shown else "Attack alert")
            shown.add("Attack alert")
            ax.annotate(f"alert, {['', 'mild', 'moderate', 'severe'][al['grade']]}\n{(o - al['t']):.0f} min early",
                        ((al["t"] - o) / 60, 1.2), textcoords="offset points", xytext=(8, -4), fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    ax.set_title("3. App: prompts, blood tests and alerts", fontsize=11, loc="left")
    for a_ in axes:
        a_.axvline(0, color="#000", lw=1.2)
    axes[2].text(0, 3.6, "attack onset ", fontsize=9, va="top", ha="right")
    axes[2].set_xlabel("Hours relative to attack onset")
    sev = {1: "mild", 2: "moderate", 3: "severe"}[int(pick["severity"])]
    fig.suptitle(f"One attack, step by step (person {user}, {sev} attack, left out of training)", fontsize=13)
    fig.text(0.01, 0.005, NOTE, fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return f"user {user}, onset t={o:.0f}, first alert {o - first_alert['t']:.0f} min before"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--user", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    root = Path(__file__).resolve().parents[1]
    out = root / cfg["data"]["out_dir"] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    runs = {"with overnight": json.loads((root / "outputs" / "metrics.json").read_text())}
    alt = root / "outputs_no_night" / "metrics.json"
    if alt.exists():
        runs["no overnight"] = json.loads(alt.read_text())
    fig_prompts_vs_caught(runs, out / "fig1_prompts_vs_caught.png")
    print("wrote", out / "fig1_prompts_vs_caught.png")

    data = prepare(cfg, str(root / cfg["data"]["raw_dir"]), log=lambda *_: None)
    limits = cfg["alerts"]["looser_limits"][0]
    candidates = [args.user] if args.user else sorted(data, key=lambda u: -len(data[u].episodes))
    for u in candidates:
        msg = fig_attack_timeline(cfg, data, u, limits, out / "fig2_attack_timeline.png")
        print(msg)
        if not msg.startswith("no caught"):
            break


if __name__ == "__main__":
    main()
