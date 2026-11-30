# Changelog

## v0.4.2 (2026-11-30): documentation refresh

- README: highlights, stack, v0.4.1 results (LightGBM vs GRU), updated run
  commands and repository layout, GRU reference.
- docs/results.md: v0.4 tables, GRU across seeds, wear-gap comparison
  (the run without the overnight signal is kept at the end).
- docs/data_and_limitations.md: GRU limitations; architecture and pipeline
  docstrings list the GRU systems.

## v0.4.1 (2026-11-30): GRU checked across seeds, GRU explanations

- `scripts/gru_seeds.py`: retrains only the GRU with another training seed on
  the same folds. Across seeds 7, 11 and 23 the GRU + blood test caught
  31-37% of attacks at ~3 prompts/day (LightGBM 24%) and 11-18% at the
  team's limits (LightGBM 9%); 1-h AUROC 0.71-0.74 (LightGBM 0.70).
- When the watch had gaps in the last 4 h (<75% worn), 1-h AUROC fell to
  0.62 for the GRU vs 0.74 for LightGBM (0.72 vs 0.69 with steady wear);
  per-person AUROC 0.62 +/- 0.15 (GRU) vs 0.65 +/- 0.13 (LightGBM).
- `WatchGRU.explain()`: "why now?" reasons for the GRU by occlusion (blank
  each signal group, measure the drop in risk); test added.
- LightGBM stays the main watch model (robust to wear gaps, exact
  explanations, more consistent across people); the GRU is the candidate.

## v0.4.0 (2026-11-30): GRU neural-network watch model

- `gru.py`: a shallow GRU (one layer, 32 units) reads the last 4 h of watch
  signals at 5-min steps (HR/RR z-scores, rates and variability weighted by
  quality, SpO2, activity, sleep) plus last night's summary and profile, and
  predicts attack risk in 15 min / 1 h / 6 h. Trained only on worn minutes.
- Compared with the LightGBM watch model under the same leave-one-person-out
  testing and app simulation ("GRU watch + blood test" in the report).
- Results (one training seed): GRU system caught 37% of attacks at ~3
  prompts/day vs 24% for LightGBM, and 13% vs 9% at the team's limits;
  1-h AUROC 0.71 vs 0.70. Not yet checked across training seeds.
- `gru:` section in configs/default.yaml; figure 1 shows the GRU; tests added.

## v0.3.1 (2026-11-23): overnight signal, prompt limits, watch-off fix

- Overnight signal (Huffaker 2018): nightly sleep HR (median, 25th
  percentile) and RR vs your previous 14 nights, plus a 3-night HR trend,
  ready at 07:00. The simulation adds a modest overnight rise before 40% of
  attacks (size is an assumption); results are reported with and without it.
- Prompt limits scored at 1 (team), 3, 4 and 5 non-attack prompts/day.
- Fix: the app no longer prompts or raises urgent alerts while the watch is
  off, and watch models train only on minutes the watch was worn (the model
  had learned "no data = risky", which overstated earlier results).
- `--set key=value` config overrides; `scripts/make_figures.py` (results
  figure, one-attack timeline); figures in `docs/figures/`.
- Results: 24% of attacks caught at ~3 prompts/day with the overnight signal
  (16% without); 9% at the team's original limits.

## v0.3.0 (2026-11-23): pipeline rebuilt for the wearable + blood test design

- Synthetic signals: wheeze removed; histamine and S1P are plasma values read
  only when a simulated test is started; SpO2 added (falls with attack
  severity; sparse background readings); exercise raises S1P.
- Baselines: HR and RR compared to your normal at rest, at night and while
  active.
- Watch model: risk of an attack in 15 min / 1 h / 6 h from HR, RR and sparse
  SpO2 (`features.py`, `models.py`).
- Blood model (`blood.py`): daily calm tests and calm baseline; outputs
  confirm (attack within 1 h), moderate+, severe, second wave; 1 ng/mL
  histamine detection-limit stress test.
- App simulator (`app.py`): risk tiers, on-demand SpO2, prompts, missed tests,
  device failures with one re-prompt, 10 min results, retest on clash, quiet
  period, cooldown, second test, urgent tier, night mode, morning check-in.
- Evaluation: leave-one-person-out with thresholds tuned on calibration people
  for the team's alarm limits; event-level scoring; answer rates 40-80%;
  comparators (HR-only, watch only, 2-of-3 rule, v0.1 continuous design).
- `configs/design_v0.2.yaml` merged into `configs/default.yaml`.
- Implementation defaults logged in `docs/decisions.md`.
- 28 tests (app simulator, blood helpers, no look-ahead).
- Finding: the watch trigger is the weak link (see README).

## v0.2.0 (2026-11-19): design update

Design and documentation release. No pipeline code changes; coding for the
new design starts in v0.3.

- New device design: wrist wearable runs continuously and prompts a
  finger-prick blood test (histamine + S1P, plasma) only when risk is high.
  Replaces the continuous implant assumed in v0.1.
- Wheeze removed as an input; SpO2 added as a sparse input.
- Blood test device returns 2 final values per test and logs every test start,
  so missed tests and device failures are told apart.
- Night mode following the Dexcom / FreeStyle Libre approach.
- New docs: `docs/design.md` (app and model flows), `docs/decisions.md`,
  `docs/sources.md`; new parameters in `configs/design_v0.2.yaml` (merged into
  `configs/default.yaml` in v0.3).
- v0.1 results kept for reference; they describe the continuous design.

## v0.1.0 (2026-11-17)

First pipeline: AAMOS-00 labels, synthetic biomarkers, personal baselines,
LightGBM heads, leave-one-person-out evaluation.
