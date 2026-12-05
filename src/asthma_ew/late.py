"""v0.7: the blood card predicts a late (secondary) asthmatic reaction.

When it is drawn
  After a yellow-zone attack (moderate): the user takes the reliever, then draws
  blood with the Tasso, docks the tube in the card and puts it in the reader,
  30-60 min after the exposure. Histamine reads at about 20 min, S1P at about
  45 min. A red zone goes straight to rescue steps and 911 with no draw.
  At most one card per attack (no second card within 24 h).

What it decides
  "Late reaction likely" if S1P has risen above the person's own baseline by
  more than the reference change value (RCV):

      RCV = z * sqrt(1 + 1/k) * sqrt(CVa^2 + CVi^2)

  CVa  analytical CV of the card's S1P value (one reading's CV / sqrt(3),
       because the card reads 3 wells per marker and averages them)
  CVi  day-to-day biological variation of S1P within a person (assumption)
  k    number of baseline draws averaged into the person's baseline
  z    one-sided; set low (1.28) because a missed late reaction is worse than
       an extra 24 h of monitoring

  Histamine is NOT used for this: plasma histamine peaks 5-10 min after
  exposure and stays at baseline during the late response (PMID 7693505).

What the app does with "likely"
  24 h of extra watch sensitivity (high-risk threshold halved), peak-flow
  checks at 3 h and 6 h (airway responsiveness rises at 3 h before the late
  response, Durham 1988), and a prompt to step up the controller within 2 h.
  "Unlikely" never cancels anything: normal monitoring continues.

Data
  AAMOS-00 has no blood data and no record of which attacks had a late
  response, so this is a simulation on the REAL attacks of the AAMOS-00
  people (so the number of cards per year is real). Who has a late response
  (57%, Durham 1988) and how much S1P rises are assumptions from
  configs/default.yaml (synthetic.s1p, late_response).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .synthetic import SEVERITY_SCALE


def rcv(cfg: dict, k_baseline: int) -> float:
    bt, lr = cfg["blood_test"], cfg["late_response"]
    cva = bt["measurement_cv"] / np.sqrt(bt.get("replicates", 1))
    cvi = lr["s1p_cv_within_person"]
    return float(lr["rcv_z"] * np.sqrt(1 + 1 / max(k_baseline, 1)) * np.sqrt(cva ** 2 + cvi ** 2))


def _cards(episodes: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Attacks that get a card: moderate (yellow zone), at most one per card_gap_hours."""
    bt = cfg["blood_test"]
    e = episodes.sort_values("onset_t")
    e = e[e["severity"] == 2] if bt.get("only_after_pef") == "yellow" else e
    keep, last = [], -np.inf
    for _, r in e.iterrows():
        if r["onset_t"] - last >= bt.get("card_gap_hours", 24) * 60:
            keep.append(r)
            last = r["onset_t"]
    return pd.DataFrame(keep)


def simulate_person(episodes: pd.DataFrame, span_days: float, cfg: dict, rng: np.random.Generator,
                    z: float | None = None) -> pd.DataFrame:
    """One simulated card per eligible attack: truth (late or not) and the card's call."""
    s, bt, lr, ct = cfg["synthetic"]["s1p"], cfg["blood_test"], cfg["late_response"], cfg["calm_test"]
    cva = bt["measurement_cv"] / np.sqrt(bt.get("replicates", 1))
    cvi = lr["s1p_cv_within_person"]
    base_true = max(0.4, rng.normal(s["baseline_mean"], s["baseline_sd"]))
    # baseline draws: onboarding days + a refresh every N days (each: biology + card noise)
    plan = sorted(set(list(ct.get("onboarding_days", [0])) +
                      list(range(ct.get("refresh_every_days", 90), int(span_days), ct.get("refresh_every_days", 90)))))
    plan = np.array([d for d in plan if d < span_days], dtype=float) * 1440
    draws = base_true * (1 + rng.normal(0, cvi, len(plan))) * (1 + rng.normal(0, cva, len(plan)))
    zz = lr["rcv_z"] if z is None else z
    rows = []
    for _, e in _cards(episodes, cfg).iterrows():
        t = e["onset_t"]
        prior = draws[plan < t]
        k = len(prior)
        base = prior.mean() if k else s["baseline_mean"]
        late = rng.random() < lr["late_share"]
        sev = SEVERITY_SCALE[int(e["severity"])]
        rise = max(0.0, rng.normal(s["rise_pct_mean"], s["rise_pct_sd"])) * sev
        if not late:
            rise *= 0.2
        # the draw lands partway up the ~45 min S1P rise
        since = rng.uniform(*lr["draw_after_exposure_min"])
        frac = min(1.0, since / s["rise_min"])
        true_now = base_true * (1 + cvi * rng.normal()) * (1 + rise * frac)
        reading = true_now * (1 + rng.normal(0, cva))
        limit = zz * np.sqrt(1 + 1 / max(k, 1)) * np.sqrt(cva ** 2 + cvi ** 2)
        rows.append({"onset_t": t, "late": late, "change": reading / base - 1, "rcv": limit,
                     "flag": reading / base - 1 > limit, "k_baseline": k})
    return pd.DataFrame(rows)


def run(data: dict, cfg: dict, log=print) -> dict:
    lr = cfg["late_response"]
    rng = np.random.default_rng([cfg["seed"], 77])
    spans = {}
    for d in data.values():
        t = d.test["t"].to_numpy()
        spans[d.user_key] = (t.max() - t.min()) / 1440 + 1
    # cards per year (deterministic: real attacks)
    cards = sum(len(_cards(d.episodes, cfg)) for d in data.values())
    pyears = sum(spans.values()) / 365.25
    ct = cfg["calm_test"]
    later_years = 365.25 / ct.get("refresh_every_days", 90)
    base_per_year = len(ct.get("onboarding_days", [0])) + later_years      # first year
    # Monte Carlo over who has late responses and the S1P values
    sweep = []
    for z in sorted(set([lr["rcv_z"], 0.5, 0.67, 0.84, 1.0, 1.28, 1.645, 1.96])):
        tp = fn = fp = tn = 0
        for _ in range(lr["sims"]):
            for d in data.values():
                r = simulate_person(d.episodes, spans[d.user_key], cfg, rng, z)
                if len(r) == 0:
                    continue
                tp += int((r["late"] & r["flag"]).sum())
                fn += int((r["late"] & ~r["flag"]).sum())
                fp += int((~r["late"] & r["flag"]).sum())
                tn += int((~r["late"] & ~r["flag"]).sum())
        sweep.append({"rcv_z": z, "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
                      "missed_late_per_100_cards": 100 * fn / max(tp + fn + fp + tn, 1),
                      "extra_monitoring_per_100_cards": 100 * fp / max(tp + fn + fp + tn, 1)})
    sweep = pd.DataFrame(sweep)
    main = sweep[np.isclose(sweep["rcv_z"], lr["rcv_z"])].iloc[0].to_dict()
    n_year = cards / pyears
    out = {
        "cards": cards, "person_years": pyears, "cards_per_year": n_year,
        "baseline_draws_per_year": base_per_year,
        "baseline_draws_later_years": later_years,
        "tests_per_year": n_year + base_per_year,
        "rcv_with_3_baseline_draws": rcv(cfg, 3),
        "main": main, "sweep": sweep,
    }
    log(f"late response: {cards} cards over {pyears:.1f} person-years ({n_year:.1f}/year + "
        f"{base_per_year:.1f} baseline draws); sensitivity {main['sensitivity']:.0%}, "
        f"specificity {main['specificity']:.0%} at z={lr['rcv_z']}")
    return out
