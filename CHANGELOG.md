# Changelog

## v0.7.1 (2026-12-05): no peak-flow meter, card calibrated to Kowal 2019

- The device has no peak-flow meter (team decision), so the morning model
  drops its peak-flow history inputs (`daily.app_inputs`). Result: 90% of
  attacks warned up to 48 h ahead at 3.2 false alarms a week (AUROC 0.71);
  87% of attacks with non-peak-flow evidence.
- The day flow is described with GINA's speech and breathlessness questions
  instead of peak-flow zones. The hourly simulator still uses its v0.5
  peak-flow check and is kept only as a comparison.
- Late-reaction S1P rise calibrated to Kowal 2019 (+28%): 83% of simulated
  late reactions flagged, 61% specificity (was 90% / 57%); limitation 20
  rewritten, limitation 22 added (labels still use the study's peak flow).

## v0.7.0 (2026-12-05): morning model at 90%, blood card for late reactions, Garmin

- New headline model (`daily.py`): one 07:00 check a day, refitted every 14
  days with the person's own earlier mornings; adds the person's attack
  history and app data from previous days (symptom questions, peak flow,
  reliever puffs). Thresholds set on the other people to catch 90% of
  attacks. Result: 90% of attacks warned up to 48 h ahead at 3.3 false
  alarms a week (24 h: 90% at 4.0); AUROC 0.71 (v0.6: 0.61, 31%).
- Blood card's role changes to predicting a late reaction (`late.py`): one
  card after a yellow-zone attack (max one per 24 h), S1P vs the person's
  baseline with a reference change value (z = 0.67), 3 readings per marker.
  90% of simulated late reactions flagged, 57% specificity. "Late likely"
  gives 24 h of extra watch sensitivity and peak-flow checks at 3 h and 6 h.
- App flow: yellow zone alerts at once; the blood test never confirms,
  grades, delays or cancels an alert. Monthly and yearly caps removed;
  three baseline draws in the first week, then one every 90 days.
- Watch: Garmin over Bluetooth (Health SDK, no Garmin cloud).
- Hourly system at the old team limits: 27% (v0.6: 21%).
- New figures (morning model, late-reaction card), 7 new tests (49 total).

## v0.6.0 (2026-12-03): GINA attack labels, day-ahead warnings, one blood test a month

- Attack labels follow GINA 2025 (Summary Guide p6, p33, Fig 9): moderate =
  worse than usual and a change in treatment (or peak flow under 80% of best
  with symptoms); severe = ER / hospital or peak flow at or below 50%. The old
  "mild" level is gone; oral steroids are moderate. Labels never use the
  watch's own HR, RR or SpO2. 136 episodes with watch data (128 moderate, 8 severe).
- Warnings count 30 min to 24 h ahead; alerts are false if no attack starts in
  the 24 h after. New 24-h risk head (y_1440). Catch rate also reported for
  attacks on worn days.
- New watch-model inputs: day-scale physiology (24-h HR level and trend;
  steps, active and sleep minutes vs the person's previous 14 days) and the
  day's pollen, air quality and weather from AAMOS-00. Profile features
  dropped (they let the trees memorise people). The GRU gets the same
  day-scale and environment inputs.
- Blood tests: at most one a month and 12 a year, baseline draws included
  (onboarding + every 90 days); no second-wave draw. Two readings per marker
  averaged (larger Tasso+ sample). With no test left, a yellow peak flow
  alerts on its own.
- Optional real peak-flow history features (`watch_pef` group) and two
  experiment scripts: `scripts/quick_eval.py` (LightGBM-only LOPO, day-ahead
  scoring) and `scripts/daily_eval.py` (one morning prediction per day).
- Results: 21% of attacks warned at the team limits (28% on worn days), GRU
  26% (35%); 55% (70% on worn days) at ~3.4 check prompts a day but ~4.6 false
  alerts a week. Day-ahead AUROC about 0.6: the team's 85% target is not
  reached on this data.
- Plain-language "why now" reasons for overnight, day-scale and pollen inputs.

## v0.5.0 (2026-12-01): match the team report's device and flow

- Peak-flow check after every prompt, action-plan zones vs personal best
  (green >= 80%, yellow 50-79%, red < 50%). Green: no blood test, 2-h quiet.
  Red: urgent alert. Yellow: blood test; a normal blood result means a PEF
  recheck 30 min later.
- Blood test only after a yellow zone; daily calm test removed; Tasso+ draw
  with histamine at 20 min and S1P at 45 min (alert waits for both).
- Research watch with continuous SpO2 (one value per 5 min while worn); two
  readings in a row at or below 92% alert at once, with an optional
  skin-tone margin (`wearable.spo2_skin_tone_margin`).
- Severity = worst of PEF zone, SpO2 at or below 92%, blood model.
- Histamine kinetics per Schwartz: peak 5-10 min, baseline within 15-60 min.
- The team's fixed rule (HR and RR > +2 z in two 5-min blocks, or SpO2 < -2 z)
  as a comparator, with the HR part paused 30 min after a reliever puff from
  the AAMOS smart-inhaler log.
- New systems: GRU + PEF + blood, team rule + PEF + blood, PEF without blood,
  v0.4 flow without PEF; blood tests per year and PEF checks per day reported.
- Results: catch rate about the same as v0.4 (7% at the team limit, 23% at
  ~3 prompts/day; GRU 27-33%) with blood draws down from ~600 to 38 a year.
- Figures redrawn for the new flow; 5 new tests (38 total).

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
