"""Run the whole pipeline: build data, train and test, simulate the app, write a report.

Usage:
    python scripts/run_pipeline.py                      # all people
    python scripts/run_pipeline.py --users 113 190 343  # quick run on a few people
    python scripts/run_pipeline.py --set synthetic.nocturnal.enabled=false --set data.out_dir=outputs_no_night
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from asthma_ew.config import load_config  # noqa: E402
from asthma_ew.pipeline import prepare, run_lopo, summarize  # noqa: E402
from asthma_ew import daily, late  # noqa: E402


def _f(v, fmt):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)


def _table(rows: list[dict], cols: list[tuple[str, str, str]]) -> str:
    out = "| " + " | ".join(h for _, h, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        out += "| " + " | ".join(_f(r[k], f) if f else str(r[k]) for k, _, f in cols) + " |\n"
    return out


def write_report(s: dict, cfg: dict, path: Path) -> None:
    main_a = cfg["adherence"]["answer_rate"]
    lim = cfg["alerts"]["limits"]
    systems = s["systems"]
    strict = s["main_limits"]
    head = [r for r in systems if r["answer_rate"] == main_a and r["limits"] in (strict, "fixed rule")]
    loose = [r for r in systems if r["limits"] not in (strict, "fixed rule")]
    adher = [r for r in systems if r["system"] == "Watch + PEF + blood test" and r["limits"] == strict]
    au = [a for a in s["per_user_auroc"] if not pd.isna(a)]
    ex = s["example_explanation"]
    lines = [
        "# Results v0.7 (leave-one-person-out, semi-synthetic data, GINA attack labels)\n\n",
        *_v07_head(s, cfg),
        f"{s['n_users']} people, {s['n_episodes']} attack episodes ({s['late_share']:.0%} simulated as late "
        "responses). Heart rate, activity and attack timing are real (AAMOS-00); breathing rate, SpO2, histamine "
        "S1P and peak flow are synthetic, and people's responses to prompts are simulated. These numbers test the "
        "design and the code, not clinical performance.\n\n",
        f"The watch was worn for at least half of the hour before {s['watch_worn_last_hour_share']:.0%} of attacks "
        "(real AAMOS-00 wear time); when it is off, nothing can trigger a test.\n\n",
        f"Overnight HR/RR change before attacks: {'on' if cfg['synthetic'].get('nocturnal', {}).get('enabled') else 'off'} "
        "(size is an assumption; see configs/default.yaml).\n\n",
        f"Thresholds are tuned on separate calibration people for at most {lim['non_attack_prompts_per_day']:g} "
        f"non-attack test prompt per day and at most {lim['false_attack_alerts_per_week']:g} false attack alert "
        f"per week, at a {main_a:.0%} answer rate.\n\n",
        f"Baseline blood draws (onboarding + 90-day refresh, not counted in the tables): "
        f"{s.get('baseline_draws_per_year', float('nan')):.1f} per person-year.\n\n",
        "## Whole system, event by event\n\n",
        "Attacks are GINA moderate-or-worse exacerbations (labels never use the watch's own signals). An attack "
        "is caught if an attack alert came 30 min to 24 h before onset; an alert is false if no attack starts in "
        "the 24 h after it. \"Worn attacks\" had the watch on for at least half of the 24 h before them. "
        "Lead = time from the first alert to onset.\n\n",
        _table(head, [("system", "System", ""), ("caught", "Caught (30 min-24 h)", ".2f"), ("caught_worn", "Caught, worn attacks", ".2f"),
                      ("caught_1h", "Caught, alert in last hour", ".2f"), ("lead_ok", "Lead >= 30 min", ".2f"),
                      ("median_lead_min", "Median lead (min)", ".0f"),
                      ("false_alerts_per_week", "False alerts / week", ".2f"),
                      ("prompts_per_day", "Test prompts / day", ".2f"),
                      ("non_attack_prompts_per_day", "Non-attack prompts / day", ".2f"),
                      ("pef_checks_per_day", "PEF checks / day", ".2f"),
                      ("blood_tests_per_year", "Blood tests / year", ".0f")]),
        "\n## Looser alarm limits (same people, thresholds re-tuned)\n\n",
        "Prompt limits count prompts not followed by an attack; the table shows all prompts per day.\n\n",
        _table(loose, [("system", "System", ""), ("limits", "Limits", ""), ("caught", "Caught (30 min-24 h)", ".2f"), ("caught_worn", "Caught, worn attacks", ".2f"),
                       ("lead_ok", "Lead >= 30 min", ".2f"), ("median_lead_min", "Median lead (min)", ".0f"),
                       ("false_alerts_per_week", "False alerts / week", ".2f"),
                       ("prompts_per_day", "Test prompts / day", ".2f"),
                       ("blood_tests_per_year", "Blood tests / year", ".0f")]),
        "\n## Answer rate (watch + PEF + blood test)\n\n",
        _table(adher, [("answer_rate", "Answer rate", ".0%"), ("caught", "Caught (30 min-24 h)", ".2f"), ("caught_worn", "Caught, worn attacks", ".2f"),
                       ("lead_ok", "Lead >= 30 min", ".2f"), ("false_alerts_per_week", "False alerts / week", ".2f"),
                       ("tests_missed_share", "Prompts missed", ".2f"), ("device_failures", "Device failures", "d"),
                       ("first_alert_confirmed", "Caught by blood test", "d"),
                       ("first_alert_urgent", "Caught by urgent tier", "d"),
                       ("first_alert_pef", "Caught by PEF zone", "d"),
                       ("first_alert_spo2", "Caught by SpO2 <= 92%", "d"),
                       ("blood_tests_per_year", "Blood tests / year", ".0f")]),
        "\n## Severity at the first alert (watch + PEF + blood test)\n\n",
        _table(adher, [("answer_rate", "Answer rate", ".0%"), ("grade_exact", "Grade exactly right", ".2f"),
                       ("grade_under", "Graded too low", ".2f"),
                       ("severe_flagged_severe", "Severe attacks graded severe", ".2f"),
                       ("second_wave_warnings_per_week", "Second-wave warnings / week", ".2f")]),
        "\n## Model level\n\n",
        "AUROC ranks risk scores (0.5 = chance). Watch outputs are scored on every 5-min check; blood outputs on "
        "simulated tests (severity only before attacks).\n\n",
        _table(s["model_level"], [("model", "Model", ""), ("output", "Output", ""), ("auroc", "AUROC", ".2f"),
                                  ("auprc", "AUPRC", ".3f"), ("prevalence", "Positive share", ".3f")]),
        f"\nPer-person AUROC of the watch model (1 h): mean {np.mean(au):.2f}, SD {np.std(au):.2f}, "
        f"range {np.min(au):.2f}-{np.max(au):.2f}\n",
    ]
    ag = [a for a in s.get("per_user_auroc_gru", []) if not pd.isna(a)]
    if ag:
        lines.append(f"Per-person AUROC of the GRU watch model (1 h): mean {np.mean(ag):.2f}, SD {np.std(ag):.2f}, "
                     f"range {np.min(ag):.2f}-{np.max(ag):.2f}\n")
    if ex:
        lines += ["\n## Example \"Why now?\" explanation (watch model)\n\n",
                  f"{ex['minutes_before_onset']:.0f} min before an attack, risk within 1 h = {ex['p']:.2f}. Reasons:\n"]
        lines += [f"- {r}\n" for r in ex["reasons"]]
    path.write_text("".join(lines), encoding="utf-8")


def _v07_head(s: dict, cfg: dict) -> list[str]:
    """v0.7 headline: the morning model and the late-reaction card."""
    d = s.get("daily")
    lt = s.get("late")
    if not d:
        return []
    main_w, main_t = cfg["daily"]["windows_h"][0], cfg["daily"]["catch_targets"][0]
    m = [r for r in d if r["window_h"] == main_w and abs(r["target"] - main_t) < 1e-9][0]
    out = [
        "## Headline: the morning check (daily model)\n\n",
        f"One check at {cfg['daily']['hour']:02d}:00 each day. Each person's alert threshold is set on the OTHER "
        f"people so that it catches {main_t:.0%} of their attacks; the person's own attacks never set it. With a "
        f"{main_w} h warning window the model caught **{m['caught']:.0%} of {m['attacks']} attacks** "
        f"({m['caught_worn']:.0%} of worn attacks, {m['caught_non_pef']:.0%} of attacks with non-peak-flow evidence) "
        f"at **{m['false_alarms_per_week']:.1f} false alarms per week** (alerts on {m['alert_mornings_share']:.0%} of "
        f"mornings; AUROC {m['auroc']:.2f}). A false alarm costs one reliever puff (ICS-formoterol).\n\n",
        _table(d, [("window_h", "Warn up to (h)", "d"), ("target", "Catch target", ".0%"), ("caught", "Caught", ".0%"),
                   ("caught_worn", "Caught, worn", ".0%"), ("caught_non_pef", "Caught, non-PEF evidence", ".0%"),
                   ("false_alarms_per_week", "False alarms / week", ".1f"),
                   ("alert_mornings_share", "Mornings with an alert", ".0%"), ("auroc", "AUROC", ".2f")]),
        "\n",
    ]
    if lt:
        mm = lt["main"]
        out += [
            "## The blood card: late-reaction prediction\n\n",
            f"One card after each yellow-zone attack (at most one per {cfg['blood_test']['card_gap_hours']} h): "
            f"{lt['cards_per_year']:.1f} cards per person-year on the real AAMOS-00 attacks, plus "
            f"{lt['baseline_draws_per_year']:.1f} baseline draws in the first year ({lt['baseline_draws_later_years']:.1f} "
            "a year after). S1P above the person's baseline by more than the RCV "
            f"(z = {cfg['late_response']['rcv_z']}, {lt['rcv_with_3_baseline_draws']:.0%} with 3 baseline draws) "
            f"flags a late reaction: sensitivity **{mm['sensitivity']:.0%}**, specificity {mm['specificity']:.0%} "
            f"(simulated; {cfg['late_response']['late_share']:.0%} of attacks followed by a late response). A missed "
            "flag still leaves normal monitoring on; a false flag adds 24 h of extra monitoring.\n\n",
            _table(lt["sweep"], [("rcv_z", "RCV z", ".2f"), ("sensitivity", "Sensitivity", ".0%"),
                                 ("specificity", "Specificity", ".0%"),
                                 ("missed_late_per_100_cards", "Missed late / 100 cards", ".1f"),
                                 ("extra_monitoring_per_100_cards", "False flags / 100 cards", ".1f")]),
            "\n## The hourly alert system (v0.6 flow, blood no longer gates alerts)\n\n",
        ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--users", type=int, nargs="*", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. synthetic.nocturnal.enabled=false")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for item in args.set:
        key, _, value = item.partition("=")
        node = cfg
        *path, last = key.split(".")
        for part in path:
            node = node[part]
        node[last] = yaml.safe_load(value)
    root = Path(__file__).resolve().parents[1]
    out_dir = root / cfg["data"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("Building data (labels, synthetic signals, baselines, features, calm tests)...")
    data = prepare(cfg, str(root / cfg["data"]["raw_dir"]), users=args.users)
    print(f"Leave-one-person-out training and app simulation on {len(data)} people...")
    res = run_lopo(cfg, data)
    summary = summarize(cfg, data, res)
    print("v0.7 morning model (personal retraining)...")
    dres = daily.run(data, cfg, str(root / cfg["data"]["raw_dir"]), log=lambda m: print(m) if "target" in m else None)
    dres.to_csv(out_dir / "daily_results.csv", index=False)
    summary["daily"] = dres.to_dict("records")
    print("v0.7 late-reaction card...")
    lres = late.run(data, cfg)
    lres["sweep"].to_csv(out_dir / "late_response_sweep.csv", index=False)
    summary["late"] = {**{k: v for k, v in lres.items() if k != "sweep"}, "sweep": lres["sweep"].to_dict("records")}

    pd.DataFrame(res["scores"]).drop(columns=["leads", "grades", "first_alert_kind"]).to_csv(
        out_dir / "person_scores.csv", index=False)
    res["watch_preds"].to_csv(out_dir / "watch_predictions.csv.gz", index=False)
    pd.concat([d.episodes for d in data.values()]).to_csv(out_dir / "episodes.csv", index=False)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    write_report(summary, cfg, out_dir / "report.md")
    print((out_dir / "report.md").read_text(encoding="utf-8"))
    print(f"Done in {time.time() - t0:.0f} s. Outputs in {out_dir}/")


if __name__ == "__main__":
    main()
