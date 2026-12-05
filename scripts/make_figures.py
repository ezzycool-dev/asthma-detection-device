"""Figures for the write-up (run after run_pipeline.py).

    python scripts/make_figures.py                       # uses outputs/ (+ outputs_no_night/ if present)
    python scripts/make_figures.py --user 514            # pick the person for the timeline

Writes to outputs/figures/:
  fig1_prompts_vs_caught.png   attacks caught vs test prompts per day, per system
  fig2_attack_timeline.png     one attack, step by step: watch -> prompt -> test -> alert
  fig3_morning_model.png       v0.7 morning model: attacks caught vs false alarms per week
  fig4_late_card.png           v0.7 blood card: missed late reactions vs false flags by RCV z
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
        "SpO2, histamine, S1P, peak flow; simulated responses (70% of prompts answered).")


def fig_prompts_vs_caught(runs: dict[str, dict], path: Path) -> None:
    """Left: caught vs prompts/day (blood-test systems). Right: caught vs false alerts (all systems)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4))
    lines = [  # (run, system, color, linestyle, marker, label)
        ("with overnight", "Watch + PEF + blood test", BLUE, "-", "o", "LightGBM watch + PEF + blood test (v0.6)"),
        ("no overnight", "Watch + PEF + blood test", BLUE, "--", "s", "Same, no overnight signal"),
        ("with overnight", "GRU watch + PEF + blood test", GREEN, "-", "P", "GRU (neural network) watch + PEF + blood test"),
        ("with overnight", "Watch + PEF (no blood test)", ORANGE, "-", "^", "Watch + PEF, no blood test"),
        ("with overnight", "Team rule + PEF + blood test", GRAY, "-", "D", "Team fixed rule + PEF + blood test"),
        ("with overnight", "Watch + blood test (v0.4 flow, no PEF)", "#555555", ":", "v", "v0.4 flow: blood test, no PEF"),
    ]
    for run_name, system, color, ls, marker, label in lines:
        if run_name not in runs:
            continue
        df = pd.DataFrame(runs[run_name]["systems"])
        d = df[(df["system"] == system) & (df["answer_rate"] == 0.7) & (df["limits"] != "fixed rule")]
        if "limit" in system:
            continue
        if d.empty:
            continue
        d = d.sort_values("false_alerts_per_week")
        if d["prompts_per_day"].max() > 0:
            dd = d.sort_values("prompts_per_day")
            a1.plot(dd["prompts_per_day"], 100 * dd["caught"], ls=ls, marker=marker, color=color, lw=2, label=label)
            for _, r in dd.head(1).iterrows():     # label the team-limit point only
                a1.annotate(f"{100 * r['caught']:.0f}%", (r["prompts_per_day"], 100 * r["caught"]),
                            textcoords="offset points", xytext={BLUE: (5, -14), ORANGE: (-34, 6), GREEN: (10, -14)}.get(color, (5, -13)),
                            fontsize=8.5, color=color)
        a2.plot(d["false_alerts_per_week"] / 7, 100 * d["caught"], ls=ls, marker=marker, color=color, lw=2,
                label=label)
    a1.set_xlabel("Test prompts per day (average)")
    a1.set_ylabel("Attacks caught (alert 30 min to 24 h before), %")
    a1.set_title("Attacks caught vs prompts per day", fontsize=12)
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    a1.set_ylim(0, 85)
    a2.set_xlabel("False attack alerts per day")
    a2.set_ylabel("Attacks caught, %")
    a2.set_title("Same results against false alarms (all designs)", fontsize=12)
    a2.legend(frameon=False, fontsize=9, loc="upper left").remove()
    a2.set_ylim(0, 85)
    fig.text(0.01, 0.01, NOTE + " First point = team limits.", fontsize=8, color="#555")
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
    alerts = [x for x in res.alerts if x["kind"] in ("confirmed", "urgent", "pef", "spo2")]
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
    lead = o - first_alert["t"]
    lo, hi = o - 360, o + 30
    r = data[user].test
    w = ((r["t"] >= lo) & (r["t"] <= hi)).to_numpy()
    rw = r.loc[w].copy()
    x = ((rw["t"] - o) / 60).to_numpy()
    sev = {1: "mild", 2: "moderate", 3: "severe"}[int(pick["severity"])]
    LIGHT_RED, LIGHT_ORANGE, SLEEP = "#fbe3e0", "#fdf0e4", "#eef0f3"

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1.15, 0.75], "hspace": 0.32})

    def shade_sleep(ax):
        asleep = rw["ctx_asleep"].fillna(0).to_numpy() > 0
        if asleep.any():
            ax.fill_between(x, 0, 1, where=asleep, transform=ax.get_xaxis_transform(), color=SLEEP, lw=0, zorder=0)

    # 1. watch signals as change from this person's normal (same units, one axis)
    ax = axes[0]
    shade_sleep(ax)
    for col, color, label in [("hr_z", RED, "Heart rate"), ("rr_z", BLUE, "Breathing rate")]:
        v = pd.Series(rw[col].to_numpy(dtype=float)).rolling(6, min_periods=2, center=True).mean()
        ax.plot(x, v, color=color, lw=2)
        ax.lines[-1].set_label(label)
    ax.axhline(0, color="#999", lw=0.8)
    ax.text(-3.0, 0.08, "this person's normal", color="#777", fontsize=8.5, va="bottom", ha="center")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=10)
    ax.set_ylabel("Change from normal\n(SDs, 30-min average)")
    ax.set_title("1  The watch: heart rate and breathing rate compared with this person's normal", loc="left",
                 fontsize=11.5, fontweight="bold")

    # 2. watch model risk with tier bands
    ax = axes[1]
    shade_sleep(ax)
    hi_thr = thr[0]
    rise_thr = thr[0] * cfg["alerts"]["rising_fraction"]
    tw = (t_u.t >= lo) & (t_u.t <= hi)
    pr = np.clip(t_u.p[tw], 1e-4, 1)
    ymin = max(1e-4, min(pr.min(), rise_thr) / 2)
    ax.plot((t_u.t[tw] - o) / 60, pr, color="#222", lw=2)
    ax.axhline(hi_thr, color=RED, ls=":", lw=1.4)
    ax.set_yscale("log")
    ax.set_ylim(ymin, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    ax.text(-2.05, hi_thr * 0.8, "prompt threshold (high tier)", color=RED, fontsize=9, va="top", ha="right")
    ax.set_ylabel("Predicted risk of an\nattack within 1 h (log)")
    ax.set_title("2  The watch model: predicted risk within 1 h, with the prompt threshold", loc="left",
                 fontsize=11.5, fontweight="bold")

    # 3. app events, labelled directly
    ax = axes[2]
    shade_sleep(ax)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axhline(0.45, color="#ccc", lw=1, zorder=1)
    style = {"missed": (GRAY, "X", "Prompt\nmissed"), "normal": (GREEN, "o", "Blood test:\nnormal"),
             "green": (GREEN, "o", "PEF:\ngreen"), "yellow": (ORANGE, "o", "PEF:\nyellow"),
             "red": (RED, "o", "PEF:\nred"),
             "high": (RED, "o", "PEF yellow ->\nblood test high"), "ok": (BLUE, "o", "Second\ntest"),
             "device_failure": (GRAY, "s", "Test\nfailed"), "late": (GRAY, "o", "Result\nafter onset")}
    events = [((q["t"] - o) / 60, *style.get(q["outcome"], (GRAY, "o", q["outcome"])))
              for q in res.prompts if lo <= q["t"] <= hi]
    q_min = cfg["prompts"]["quiet_after_normal_min"]
    labelled = False
    for q in res.prompts:
        retested = any(x["kind"] == "retest" and 0 < x["t"] - q["t"] <= 60 for x in res.prompts) or any(
            0 < x["t"] - q["t"] < 120 for x in res.prompts)                  # another check inside = no quiet span
        if q["outcome"] == "green" and lo <= q["t"] <= hi and not retested:
            qs = (q["t"] - o) / 60 + cfg["peak_flow"]["check_min"] / 60
            ax.axvspan(qs, qs + q_min / 60, ymin=0.3, ymax=0.6, color="#e8f3e3", zorder=0)
            labelled = qs + q_min / 60
    if labelled:
        ax.text(labelled - 0.05, 0.36, "quiet 2 h after a green PEF", color=GREEN, fontsize=8.5,
                ha="right", va="center")
    last_x, level = -99.0, 0
    for ex, c, mk, lab in sorted(events):
        level = 1 - level if ex - last_x < 0.45 else 0
        ax.scatter(ex, 0.45, color=c, marker=mk, s=110, zorder=3, edgecolor="white", linewidth=1)
        ax.text(ex, 0.72 if level == 0 else 0.05, lab, color=c, fontsize=9, ha="center",
                va="bottom", fontweight="bold")
        last_x = ex
    ax.set_title("3  The app: prompts, peak-flow checks and Tasso blood tests", loc="left", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Hours before the attack starts")

    # alert and onset lines across every panel
    ax_alert = -lead / 60
    for a_ in axes:
        a_.axvline(ax_alert, color=RED, ls="--", lw=1.6, zorder=2)
        a_.axvline(0, color="#111", lw=1.6, zorder=2)
    axes[1].text(ax_alert + 0.08, 0.55, f"Alert sent\n({sev}, {lead:.0f} min early)", color=RED, fontsize=9.5,
                 fontweight="bold", ha="left", va="top")
    axes[2].text(0.05, 0.95, "Attack\nstarts", color="#111", fontsize=9.5, fontweight="bold", ha="left", va="top")
    axes[2].set_xlim(-6, 0.5)
    axes[2].set_xticks(range(-6, 1))
    axes[2].set_xticklabels([f"{-h} h" if h else "0" for h in range(-6, 1)])
    if (rw["ctx_asleep"].fillna(0) > 0).any():
        axes[0].text(0.995, 0.97, "gray = asleep (no prompts at night)", transform=axes[0].transAxes, fontsize=8.5,
                     color="#777", ha="right", va="top")

    why = {"confirmed": "a yellow peak flow and a high blood test raised", "pef": "a low peak flow raised",
           "spo2": "SpO2 at or below 92% raised", "urgent": "the urgent tier raised"}.get(first_alert["kind"], "raised")
    fig.suptitle(f"One {sev} attack, step by step: {why} the alert {lead:.0f} minutes before onset",
                 fontsize=13.5, fontweight="bold", x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.955, f"Person {user}, left out of training. Red dashed line: alert sent. Black line: attack starts.", fontsize=9.5, color="#444")
    fig.text(0.01, 0.005, NOTE, fontsize=8, color="#666")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.08)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return f"user {user}, onset t={o:.0f}, first alert {o - first_alert['t']:.0f} min before"


def fig_morning_model(daily_csv: Path, metrics: dict, path: Path) -> None:
    """v0.7: attacks caught vs false alarms per week, 48 h and 24 h windows."""
    d = pd.read_csv(daily_csv)
    fig, ax = plt.subplots(figsize=(7.2, 5))
    for wh, col in [(48, BLUE), (24, ORANGE)]:
        g = d[d["window_h"] == wh].sort_values("false_alarms_per_week")
        ax.plot(g["false_alarms_per_week"], 100 * g["caught"], "o-", color=col, lw=2,
                label=f"Morning model, warns up to {wh} h ahead")
        for _, r in g.iterrows():
            ax.annotate(f"target {r['target']:.0%}", (r["false_alarms_per_week"], 100 * r["caught"]),
                        textcoords="offset points", xytext=(6, -12), fontsize=9, color=col)
    ax.axhspan(85, 90, color=GREEN, alpha=0.12, label="Team target (85-90%)")
    ax.set_xlabel("False alarms per week (each = one reliever puff)")
    ax.set_ylabel("Attacks caught (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(left=0)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("v0.7 morning check: catch rate vs false alarms", loc="left")
    fig.text(0.01, 0.01, NOTE, fontsize=7, color=GRAY, wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_late_card(sweep_csv: Path, path: Path, z_main: float) -> None:
    """v0.7: the blood card's late-reaction call at different RCV z values."""
    s = pd.read_csv(sweep_csv).sort_values("rcv_z")
    fig, ax = plt.subplots(figsize=(7.2, 5))
    ax.plot(100 * (1 - s["specificity"]), 100 * s["sensitivity"], "o-", color=BLUE, lw=2)
    for _, r in s.iterrows():
        bold = abs(r["rcv_z"] - z_main) < 1e-9
        ax.annotate(f"z = {r['rcv_z']:.2f}" + (" (used)" if bold else ""),
                    (100 * (1 - r["specificity"]), 100 * r["sensitivity"]), textcoords="offset points",
                    xytext=(6, -12), fontsize=9, color=RED if bold else GRAY, weight="bold" if bold else "normal")
    ax.set_xlabel("Cards flagged without a late reaction (%)  -> extra 24 h monitoring")
    ax.set_ylabel("Late reactions flagged (%)")
    ax.set_ylim(50, 100)
    ax.set_xlim(left=0)
    ax.set_title("v0.7 blood card: late-reaction call (S1P vs personal RCV)", loc="left")
    fig.text(0.01, 0.01, "Simulated S1P values on the real AAMOS-00 attacks; assumptions in configs/default.yaml.",
             fontsize=7, color=GRAY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=170)
    plt.close(fig)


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
    od = root / cfg["data"]["out_dir"]
    if (od / "daily_results.csv").exists():
        fig_morning_model(od / "daily_results.csv", runs["with overnight"], out / "fig3_morning_model.png")
        print("wrote", out / "fig3_morning_model.png")
    if (od / "late_response_sweep.csv").exists():
        fig_late_card(od / "late_response_sweep.csv", out / "fig4_late_card.png", cfg["late_response"]["rcv_z"])
        print("wrote", out / "fig4_late_card.png")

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
