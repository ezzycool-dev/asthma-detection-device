# Results v0.6 (leave-one-person-out, semi-synthetic data, GINA attack labels)

20 people, 136 attack episodes (35% simulated as late responses). Heart rate, activity and attack timing are real (AAMOS-00); breathing rate, SpO2, histamine S1P and peak flow are synthetic, and people's responses to prompts are simulated. These numbers test the design and the code, not clinical performance.

The watch was worn for at least half of the hour before 71% of attacks (real AAMOS-00 wear time); when it is off, nothing can trigger a test.

Overnight HR/RR change before attacks: on (size is an assumption; see configs/default.yaml).

Thresholds are tuned on separate calibration people for at most 1 non-attack test prompt per day and at most 1 false attack alert per week, at a 70% answer rate.

Baseline blood draws (onboarding + 90-day refresh, not counted in the tables): 2.3 per person-year.

## Whole system, event by event

Attacks are GINA moderate-or-worse exacerbations (labels never use the watch's own signals). An attack is caught if an attack alert came 30 min to 24 h before onset; an alert is false if no attack starts in the 24 h after it. "Worn attacks" had the watch on for at least half of the 24 h before them. Lead = time from the first alert to onset.

| System | Caught (30 min-24 h) | Caught, worn attacks | Caught, alert in last hour | Lead >= 30 min | Median lead (min) | False alerts / week | Test prompts / day | Non-attack prompts / day | PEF checks / day | Blood tests / year |
|---|---|---|---|---|---|---|---|---|---|---|
| Watch + PEF + blood test | 0.21 | 0.28 | 0.01 | 0.21 | 592 | 0.97 | 0.99 | 0.84 | 0.84 | 10 |
| GRU watch + PEF + blood test | 0.26 | 0.35 | 0.00 | 0.26 | 688 | 0.82 | 1.09 | 0.89 | 0.77 | 8 |
| Team rule + PEF + blood test | 0.18 | 0.24 | 0.01 | 0.18 | 715 | 0.92 | 0.45 | 0.39 | 0.49 | 6 |
| Watch + PEF (no blood test) | 0.26 | 0.35 | 0.00 | 0.26 | 599 | 0.97 | 1.00 | 0.85 | 0.83 | 0 |
| Watch + blood test (v0.4 flow, no PEF) | 0.14 | 0.19 | 0.00 | 0.14 | 772 | 0.61 | 0.97 | 0.82 | 0.00 | 13 |
| Watch only (no PEF, no blood test) | 0.03 | 0.04 | 0.00 | 0.03 | 388 | 0.03 | 0.00 | 0.00 | 0.00 | 0 |
| GRU watch only (no PEF, no blood test) | 0.05 | 0.07 | 0.00 | 0.05 | 740 | 0.05 | 0.00 | 0.00 | 0.00 | 0 |
| Team rule alone (no PEF, no blood test) | 0.39 | 0.48 | 0.00 | 0.39 | 975 | 4.46 | 0.00 | 0.00 | 0.00 | 0 |
| 2-of-3 rule (HR, RR) | 0.82 | 1.00 | 0.00 | 0.82 | 1360 | 43.89 | 0.00 | 0.00 | 0.00 | 0 |

## Looser alarm limits (same people, thresholds re-tuned)

Prompt limits count prompts not followed by an attack; the table shows all prompts per day.

| System | Limits | Caught (30 min-24 h) | Caught, worn attacks | Lead >= 30 min | Median lead (min) | False alerts / week | Test prompts / day | Blood tests / year |
|---|---|---|---|---|---|---|---|---|
| Watch + PEF + blood test | 3 prompt/day, 1 false alert/week | 0.55 | 0.70 | 0.55 | 931 | 4.59 | 3.41 | 12 |
| GRU watch + PEF + blood test | 3 prompt/day, 1 false alert/week | 0.52 | 0.66 | 0.52 | 985 | 5.73 | 3.70 | 11 |
| Watch + PEF (no blood test) | 3 prompt/day, 1 false alert/week | 0.54 | 0.68 | 0.54 | 998 | 4.79 | 3.39 | 0 |
| Watch + PEF + blood test | 3 prompt/day, 3 false alert/week | 0.55 | 0.70 | 0.55 | 931 | 4.62 | 3.41 | 12 |
| GRU watch + PEF + blood test | 3 prompt/day, 3 false alert/week | 0.52 | 0.66 | 0.52 | 960 | 5.74 | 3.71 | 11 |
| Watch + PEF (no blood test) | 3 prompt/day, 3 false alert/week | 0.54 | 0.68 | 0.54 | 998 | 4.79 | 3.39 | 0 |
| Watch + PEF + blood test | 5 prompt/day, 7 false alert/week | 0.62 | 0.78 | 0.62 | 1088 | 9.88 | 5.63 | 13 |
| GRU watch + PEF + blood test | 5 prompt/day, 7 false alert/week | 0.68 | 0.83 | 0.68 | 1022 | 12.42 | 5.82 | 14 |
| Watch + PEF (no blood test) | 5 prompt/day, 7 false alert/week | 0.66 | 0.82 | 0.66 | 1112 | 10.07 | 5.65 | 0 |

## Answer rate (watch + PEF + blood test)

| Answer rate | Caught (30 min-24 h) | Caught, worn attacks | Lead >= 30 min | False alerts / week | Prompts missed | Device failures | Caught by blood test | Caught by urgent tier | Caught by PEF zone | Caught by SpO2 <= 92% | Blood tests / year |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 70% | 0.21 | 0.28 | 0.21 | 0.97 | 0.29 | 1 | 2 | 10 | 16 | 0 | 10 |
| 60% | 0.22 | 0.30 | 0.22 | 0.96 | 0.39 | 1 | 2 | 11 | 17 | 0 | 9 |
| 80% | 0.25 | 0.34 | 0.25 | 0.92 | 0.19 | 2 | 5 | 11 | 18 | 0 | 10 |
| 40% | 0.20 | 0.27 | 0.20 | 0.74 | 0.62 | 2 | 5 | 12 | 10 | 0 | 8 |

## Severity at the first alert (watch + PEF + blood test)

| Answer rate | Grade exactly right | Graded too low | Severe attacks graded severe | Second-wave warnings / week |
|---|---|---|---|---|
| 70% | 1.00 | 0.00 | - | 0.00 |
| 60% | 1.00 | 0.00 | - | 0.00 |
| 80% | 1.00 | 0.00 | - | 0.00 |
| 40% | 1.00 | 0.00 | - | 0.00 |

## Model level

AUROC ranks risk scores (0.5 = chance). Watch outputs are scored on every 5-min check; blood outputs on simulated tests (severity only before attacks).

| Model | Output | AUROC | AUPRC | Positive share |
|---|---|---|---|---|
| Watch model | y_15 | 0.72 | 0.003 | 0.001 |
| Watch model | y_60 | 0.65 | 0.016 | 0.004 |
| Watch model | y_360 | 0.58 | 0.048 | 0.023 |
| Watch model | y_1440 | 0.59 | 0.173 | 0.095 |
| HR-only watch model | y_60 | 0.48 | 0.004 | 0.004 |
| Continuous biomarkers (v0.1) | y_60 | 0.79 | 0.151 | 0.004 |
| 2-of-3 rule | y_60 | 0.57 | 0.006 | 0.004 |
| Team fixed rule | y_60 | 0.52 | 0.005 | 0.004 |
| GRU watch model | y_60 | 0.73 | 0.029 | 0.004 |
| Blood model | y_60 | 0.69 | 0.213 | 0.063 |
| Blood model | sev_moderate | - | - | 1.000 |
| Blood model | sev_severe | 0.49 | 0.148 | 0.059 |
| Blood model | wave | 0.56 | 0.508 | 0.443 |

Per-person AUROC of the watch model (1 h): mean 0.65, SD 0.12, range 0.38-0.83
Per-person AUROC of the GRU watch model (1 h): mean 0.72, SD 0.09, range 0.49-0.85

## Example "Why now?" explanation (watch model)

50 min before an attack, risk within 1 h = 0.78. Reasons:
- the overnight reading is recent
- last night's breathing rate was above your normal
- breathing rate is 18

## Day-ahead experiments (scripts/quick_eval.py, scripts/daily_eval.py)

LightGBM only, leave-one-person-out, GINA labels. Thresholds here are picked on the pooled test predictions, so these
numbers are optimistic and only compare ideas.

| Experiment | AUROC | Attacks warned 30 min-24 h ahead at <= 1 false alert/week |
|---|---|---|
| 24-h head, every 5 min, watch features | 0.59 | 29% |
| ... plus pollen / air quality / weather | 0.58 | 27% |
| ... plus day-scale physiology, no profile features | 0.60 | 29% |
| ... plus real Bluetooth peak-flow history | 0.59 | 27% |
| 1-h head scored over 24 h | 0.65 | 19% (56% at <= 3 false alerts/week) |
| 15-min head scored over 24 h | 0.76 | 12% (52% at <= 3 false alerts/week) |
| One morning prediction a day, all features | 0.61 | 31% of attack days |
| Same, smaller trees | 0.62 | 33% |
| Same, scored against the person's own last 14 mornings | 0.60 | 33% |
| Same, logistic regression | 0.58 | 27% |

Pollen and air quality helped the morning model (AUROC 0.56 without them, 0.61 with them) but not the 5-min model.
None of the variants comes near the team's 85% target: on this data, heart rate, activity, sleep and weather
carry only a weak day-ahead signal.


---

# Previous version (v0.5, ATS/ERS labels, 6-h window)


20 people, 121 attack episodes (28% simulated as late responses). Heart rate, activity and attack timing are real (AAMOS-00); breathing rate, SpO2, histamine S1P and peak flow are synthetic, and people's responses to prompts are simulated. These numbers test the design and the code, not clinical performance.

The watch was worn for at least half of the hour before 64% of attacks (real AAMOS-00 wear time); when it is off, nothing can trigger a test.

Overnight HR/RR change before attacks: on (size is an assumption; see configs/default.yaml).

Thresholds are tuned on separate calibration people for at most 1 non-attack test prompt per day and at most 1 false attack alert per week, at a 70% answer rate.

## Whole system, event by event

An attack is caught if an attack alert came in the 6 h before onset. Lead = time from the first alert to onset.

| System | Caught (6 h) | Caught, alert in last hour | Lead >= 15 min | Median lead (min) | False alerts / week | Test prompts / day | Non-attack prompts / day | PEF checks / day | Blood tests / year |
|---|---|---|---|---|---|---|---|---|---|
| Watch + PEF + blood test | 0.07 | 0.01 | 0.07 | 178 | 0.67 | 0.83 | 0.78 | 0.70 | 38 |
| GRU watch + PEF + blood test | 0.07 | 0.00 | 0.07 | 220 | 0.75 | 0.90 | 0.83 | 0.60 | 58 |
| Team rule + PEF + blood test | 0.06 | 0.00 | 0.06 | 236 | 0.72 | 0.37 | 0.34 | 0.40 | 22 |
| Watch + PEF (no blood test) | 0.11 | 0.06 | 0.08 | 54 | 0.75 | 0.86 | 0.80 | 0.71 | 0 |
| Watch + blood test (v0.4 flow, no PEF) | 0.07 | 0.04 | 0.05 | 45 | 1.03 | 0.89 | 0.84 | 0.00 | 301 |
| Watch only (no PEF, no blood test) | 0.01 | 0.01 | 0.01 | 60 | 0.07 | 0.00 | 0.00 | 0.00 | 0 |
| GRU watch only (no PEF, no blood test) | 0.07 | 0.04 | 0.04 | 15 | 0.27 | 0.00 | 0.00 | 0.00 | 0 |
| Team rule alone (no PEF, no blood test) | 0.25 | 0.12 | 0.17 | 62 | 3.89 | 0.00 | 0.00 | 0.00 | 0 |
| 2-of-3 rule (HR, RR) | 0.65 | 0.05 | 0.63 | 290 | 46.70 | 0.00 | 0.00 | 0.00 | 0 |

## Looser alarm limits (same people, thresholds re-tuned)

Prompt limits count prompts not followed by an attack; the table shows all prompts per day.

| System | Limits | Caught (6 h) | Lead >= 15 min | Median lead (min) | False alerts / week | Test prompts / day | Blood tests / year |
|---|---|---|---|---|---|---|---|
| Watch + PEF + blood test | 3 prompt/day, 7 false alert/week | 0.23 | 0.21 | 195 | 4.00 | 2.90 | 174 |
| GRU watch + PEF + blood test | 3 prompt/day, 7 false alert/week | 0.27 | 0.25 | 165 | 3.43 | 2.51 | 140 |
| Watch + PEF (no blood test) | 3 prompt/day, 7 false alert/week | 0.26 | 0.24 | 180 | 4.12 | 2.96 | 0 |
| Watch + PEF + blood test | 4 prompt/day, 7 false alert/week | 0.21 | 0.20 | 232 | 5.58 | 3.88 | 207 |
| GRU watch + PEF + blood test | 4 prompt/day, 7 false alert/week | 0.33 | 0.29 | 215 | 4.79 | 3.40 | 174 |
| Watch + PEF (no blood test) | 4 prompt/day, 7 false alert/week | 0.33 | 0.27 | 216 | 5.99 | 3.85 | 0 |
| Watch + PEF + blood test | 5 prompt/day, 7 false alert/week | 0.21 | 0.21 | 175 | 7.25 | 4.71 | 234 |
| GRU watch + PEF + blood test | 5 prompt/day, 7 false alert/week | 0.31 | 0.28 | 245 | 6.42 | 4.26 | 188 |
| Watch + PEF (no blood test) | 5 prompt/day, 7 false alert/week | 0.32 | 0.31 | 222 | 8.27 | 4.79 | 0 |

## Answer rate (watch + PEF + blood test)

| Answer rate | Caught (6 h) | Lead >= 15 min | False alerts / week | Prompts missed | Device failures | Caught by blood test | Caught by urgent tier | Caught by PEF zone | Caught by SpO2 <= 92% | Blood tests / year |
|---|---|---|---|---|---|---|---|---|---|---|
| 70% | 0.07 | 0.07 | 0.67 | 0.30 | 8 | 7 | 2 | 0 | 0 | 38 |
| 60% | 0.08 | 0.06 | 0.67 | 0.41 | 4 | 9 | 1 | 0 | 0 | 33 |
| 80% | 0.08 | 0.08 | 0.63 | 0.20 | 10 | 8 | 2 | 0 | 0 | 45 |
| 40% | 0.07 | 0.07 | 0.62 | 0.59 | 5 | 7 | 2 | 0 | 0 | 28 |

## Severity at the first alert (watch + PEF + blood test)

| Answer rate | Grade exactly right | Graded too low | Severe attacks graded severe | Second-wave warnings / week |
|---|---|---|---|---|
| 70% | 0.78 | 0.11 | - | 0.02 |
| 60% | 0.70 | 0.10 | - | 0.01 |
| 80% | 0.70 | 0.10 | - | 0.01 |
| 40% | 0.67 | 0.00 | - | 0.01 |

## Model level

AUROC ranks risk scores (0.5 = chance). Watch outputs are scored on every 5-min check; blood outputs on simulated tests (severity only before attacks).

| Model | Output | AUROC | AUPRC | Positive share |
|---|---|---|---|---|
| Watch model | y_15 | 0.77 | 0.016 | 0.001 |
| Watch model | y_60 | 0.72 | 0.019 | 0.004 |
| Watch model | y_360 | 0.65 | 0.053 | 0.026 |
| HR-only watch model | y_60 | 0.62 | 0.008 | 0.004 |
| Continuous biomarkers (v0.1) | y_60 | 0.80 | 0.165 | 0.004 |
| 2-of-3 rule | y_60 | 0.55 | 0.006 | 0.004 |
| Team fixed rule | y_60 | 0.52 | 0.005 | 0.004 |
| GRU watch model | y_60 | 0.76 | 0.045 | 0.004 |
| Blood model | y_60 | 0.73 | 0.230 | 0.068 |
| Blood model | sev_moderate | 0.47 | 0.695 | 0.702 |
| Blood model | sev_severe | 0.51 | 0.111 | 0.107 |
| Blood model | wave | 0.58 | 0.534 | 0.474 |

Per-person AUROC of the watch model (1 h): mean 0.65, SD 0.16, range 0.21-0.82
Per-person AUROC of the GRU watch model (1 h): mean 0.66, SD 0.17, range 0.25-0.84

## Example "Why now?" explanation (watch model)

60 min before an attack, risk within 1 h = 0.32. Reasons:
- night age h
- night rr z
- heart rate has been unusually changeable over the last hour


---

# Previous version (v0.4 flow: blood test after every prompt, daily calm test)


20 people, 121 attack episodes (28% simulated as late responses). Heart rate, activity and attack timing are real (AAMOS-00); breathing rate, SpO2, histamine and S1P are synthetic, and people's responses to prompts are simulated. These numbers test the design and the code, not clinical performance.

The watch was worn for at least half of the hour before 64% of attacks (real AAMOS-00 wear time); when it is off, nothing can trigger a test.

Overnight HR/RR change before attacks: on (size is an assumption; see configs/default.yaml).

Thresholds are tuned on separate calibration people for at most 1 non-attack test prompt per day and at most 1 false attack alert per week, at a 70% answer rate.

## Whole system, event by event

An attack is caught if an attack alert came in the 6 h before onset. Lead = time from the first alert to onset.

| System | Caught (6 h) | Caught, alert in last hour | Lead >= 15 min | Median lead (min) | False alerts / week | Test prompts / day | Non-attack prompts / day |
|---|---|---|---|---|---|---|---|
| Watch + blood test | 0.09 | 0.04 | 0.07 | 67 | 0.86 | 0.90 | 0.85 |
| Watch + blood test, 1 ng/mL histamine limit | 0.07 | 0.02 | 0.07 | 120 | 0.81 | 0.86 | 0.81 |
| HR-only watch + blood test | 0.05 | 0.03 | 0.03 | 32 | 0.95 | 0.95 | 0.93 |
| Watch only (no blood test) | 0.00 | 0.00 | 0.00 | - | 0.03 | 0.00 | 0.00 |
| GRU watch + blood test | 0.13 | 0.06 | 0.12 | 167 | 0.91 | 0.76 | 0.69 |
| GRU watch only (no blood test) | 0.08 | 0.03 | 0.07 | 130 | 0.45 | 0.00 | 0.00 |
| Continuous biomarkers (v0.1 design) | 0.12 | 0.12 | 0.07 | 15 | 0.08 | 0.00 | 0.00 |
| 2-of-3 rule (HR, RR) | 0.65 | 0.05 | 0.63 | 290 | 46.70 | 0.00 | 0.00 |

## Looser alarm limits (same people, thresholds re-tuned)

Prompt limits count prompts not followed by an attack; the table shows all prompts per day.

| System | Limits | Caught (6 h) | Lead >= 15 min | Median lead (min) | False alerts / week | Test prompts / day |
|---|---|---|---|---|---|---|
| Watch + blood test | 3 prompt/day, 7 false alert/week | 0.24 | 0.21 | 150 | 6.74 | 2.94 |
| HR-only watch + blood test | 3 prompt/day, 7 false alert/week | 0.21 | 0.20 | 122 | 6.23 | 2.87 |
| Watch only (no blood test) | 3 prompt/day, 7 false alert/week | 0.18 | 0.17 | 270 | 5.46 | 0.00 |
| GRU watch + blood test | 3 prompt/day, 7 false alert/week | 0.37 | 0.34 | 242 | 6.08 | 2.84 |
| GRU watch only (no blood test) | 3 prompt/day, 7 false alert/week | 0.26 | 0.22 | 198 | 6.23 | 0.00 |
| Continuous biomarkers (v0.1 design) | 3 prompt/day, 7 false alert/week | 0.71 | 0.57 | 20 | 11.01 | 0.00 |
| Watch + blood test | 4 prompt/day, 7 false alert/week | 0.25 | 0.21 | 106 | 6.42 | 3.80 |
| HR-only watch + blood test | 4 prompt/day, 7 false alert/week | 0.21 | 0.17 | 72 | 6.75 | 3.87 |
| Watch only (no blood test) | 4 prompt/day, 7 false alert/week | 0.18 | 0.17 | 270 | 5.46 | 0.00 |
| GRU watch + blood test | 4 prompt/day, 7 false alert/week | 0.37 | 0.34 | 207 | 6.19 | 3.68 |
| GRU watch only (no blood test) | 4 prompt/day, 7 false alert/week | 0.26 | 0.22 | 198 | 6.23 | 0.00 |
| Continuous biomarkers (v0.1 design) | 4 prompt/day, 7 false alert/week | 0.71 | 0.57 | 20 | 11.01 | 0.00 |
| Watch + blood test | 5 prompt/day, 7 false alert/week | 0.23 | 0.18 | 132 | 6.73 | 4.85 |
| HR-only watch + blood test | 5 prompt/day, 7 false alert/week | 0.20 | 0.19 | 125 | 7.47 | 4.69 |
| Watch only (no blood test) | 5 prompt/day, 7 false alert/week | 0.18 | 0.17 | 270 | 5.46 | 0.00 |
| GRU watch + blood test | 5 prompt/day, 7 false alert/week | 0.30 | 0.26 | 208 | 6.16 | 4.49 |
| GRU watch only (no blood test) | 5 prompt/day, 7 false alert/week | 0.26 | 0.22 | 198 | 6.23 | 0.00 |
| Continuous biomarkers (v0.1 design) | 5 prompt/day, 7 false alert/week | 0.71 | 0.57 | 20 | 11.01 | 0.00 |

## Answer rate (watch + blood test)

| Answer rate | Caught (6 h) | Lead >= 15 min | False alerts / week | Prompts missed | Device failures | Caught by blood test | Caught by urgent tier |
|---|---|---|---|---|---|---|---|
| 70% | 0.09 | 0.07 | 0.86 | 0.30 | 46 | 10 | 1 |
| 60% | 0.06 | 0.06 | 0.80 | 0.41 | 49 | 6 | 1 |
| 80% | 0.08 | 0.07 | 0.84 | 0.20 | 63 | 10 | 0 |
| 40% | 0.06 | 0.05 | 0.77 | 0.59 | 41 | 7 | 0 |

## Severity at the first alert (watch + blood test)

| Answer rate | Grade exactly right | Graded too low | Severe attacks graded severe | Second-wave warnings / week |
|---|---|---|---|---|
| 70% | 0.73 | 0.09 | - | 0.00 |
| 60% | 0.71 | 0.00 | - | 0.00 |
| 80% | 0.70 | 0.10 | - | 0.00 |
| 40% | 1.00 | 0.00 | - | 0.00 |

## Model level

AUROC ranks risk scores (0.5 = chance). Watch outputs are scored on every 5-min check; blood outputs on simulated tests (severity only before attacks).

| Model | Output | AUROC | AUPRC | Positive share |
|---|---|---|---|---|
| Watch model | y_15 | 0.77 | 0.008 | 0.001 |
| Watch model | y_60 | 0.70 | 0.013 | 0.004 |
| Watch model | y_360 | 0.64 | 0.058 | 0.026 |
| HR-only watch model | y_60 | 0.62 | 0.008 | 0.004 |
| Continuous biomarkers (v0.1) | y_60 | 0.79 | 0.114 | 0.004 |
| 2-of-3 rule | y_60 | 0.55 | 0.006 | 0.004 |
| GRU watch model | y_60 | 0.71 | 0.026 | 0.004 |
| Blood model | y_60 | 0.73 | 0.226 | 0.068 |
| Blood model | sev_moderate | 0.53 | 0.716 | 0.702 |
| Blood model | sev_severe | 0.50 | 0.113 | 0.107 |
| Blood model | wave | 0.58 | 0.535 | 0.474 |

Per-person AUROC of the watch model (1 h): mean 0.65, SD 0.13, range 0.35-0.81
Per-person AUROC of the GRU watch model (1 h): mean 0.62, SD 0.15, range 0.30-0.82

## Example "Why now?" explanation (watch model)

15 min before an attack, risk within 1 h = 0.08. Reasons:
- night age h
- night hr z
- night rr z

## GRU across training seeds (v0.4.1)

The GRU watch model was re-trained with two more seeds on the same folds (`scripts/gru_seeds.py`); the blood model and threshold tuning are unchanged.

| Seed | Caught, team limit | Caught, ~3 prompts/day | False alerts/week (~3/day) | 1-h AUROC |
|---|---|---|---|---|
| 7 | 0.13 | 0.37 | 6.08 | 0.71 |
| 11 | 0.11 | 0.37 | 5.93 | 0.73 |
| 23 | 0.18 | 0.31 | 6.46 | 0.74 |
| LightGBM (for reference) | 0.09 | 0.24 | 6.74 | 0.70 |

**Wear gaps.** Scored on 5-min checks while the watch is on, split by how much of the previous 4 h it was worn (seed 7):

| Recent wear | LightGBM AUROC | GRU AUROC |
|---|---|---|
| >= 90% of the last 4 h | 0.69 | 0.72 |
| < 75% of the last 4 h | **0.74** | **0.62** |

Only 50 attack-window checks fall in the gappy group, so that split is indicative. Per-person AUROC (1 h): LightGBM 0.65 +/- 0.13, GRU 0.62 +/- 0.15.


---

# Same run without the overnight signal

20 people, 121 attack episodes (28% simulated as late responses). Heart rate, activity and attack timing are real (AAMOS-00); breathing rate, SpO2, histamine and S1P are synthetic, and people's responses to prompts are simulated. These numbers test the design and the code, not clinical performance.

The watch was worn for at least half of the hour before 64% of attacks (real AAMOS-00 wear time); when it is off, nothing can trigger a test.

Overnight HR/RR change before attacks: off (size is an assumption; see configs/default.yaml).

Thresholds are tuned on separate calibration people for at most 1 non-attack test prompt per day and at most 1 false attack alert per week, at a 70% answer rate.

## Whole system, event by event

An attack is caught if an attack alert came in the 6 h before onset. Lead = time from the first alert to onset.

| System | Caught (6 h) | Caught, alert in last hour | Lead >= 15 min | Median lead (min) | False alerts / week | Test prompts / day | Non-attack prompts / day |
|---|---|---|---|---|---|---|---|
| Watch + blood test | 0.02 | 0.01 | 0.02 | 328 | 0.79 | 0.71 | 0.69 |
| Watch + blood test, 1 ng/mL histamine limit | 0.02 | 0.01 | 0.02 | 336 | 0.81 | 0.72 | 0.70 |
| HR-only watch + blood test | 0.03 | 0.02 | 0.03 | 38 | 1.02 | 0.93 | 0.91 |
| Watch only (no blood test) | 0.00 | 0.00 | 0.00 | - | 0.01 | 0.00 | 0.00 |
| Continuous biomarkers (v0.1 design) | 0.07 | 0.06 | 0.05 | 15 | 0.05 | 0.00 | 0.00 |
| 2-of-3 rule (HR, RR) | 0.64 | 0.06 | 0.64 | 275 | 46.48 | 0.00 | 0.00 |

## Looser alarm limits (same people, thresholds re-tuned)

Prompt limits count prompts not followed by an attack; the table shows all prompts per day.

| System | Limits | Caught (6 h) | Lead >= 15 min | Median lead (min) | False alerts / week | Test prompts / day |
|---|---|---|---|---|---|---|
| Watch + blood test | 3 prompt/day, 7 false alert/week | 0.16 | 0.16 | 107 | 6.24 | 2.73 |
| HR-only watch + blood test | 3 prompt/day, 7 false alert/week | 0.17 | 0.14 | 40 | 6.81 | 2.83 |
| Watch only (no blood test) | 3 prompt/day, 7 false alert/week | 0.07 | 0.07 | 292 | 4.47 | 0.00 |
| Continuous biomarkers (v0.1 design) | 3 prompt/day, 7 false alert/week | 0.82 | 0.67 | 25 | 10.19 | 0.00 |
| Watch + blood test | 4 prompt/day, 7 false alert/week | 0.19 | 0.15 | 53 | 6.53 | 3.59 |
| HR-only watch + blood test | 4 prompt/day, 7 false alert/week | 0.12 | 0.12 | 115 | 6.26 | 3.80 |
| Watch only (no blood test) | 4 prompt/day, 7 false alert/week | 0.07 | 0.07 | 292 | 4.47 | 0.00 |
| Continuous biomarkers (v0.1 design) | 4 prompt/day, 7 false alert/week | 0.82 | 0.67 | 25 | 10.19 | 0.00 |
| Watch + blood test | 5 prompt/day, 7 false alert/week | 0.19 | 0.18 | 116 | 6.51 | 4.55 |
| HR-only watch + blood test | 5 prompt/day, 7 false alert/week | 0.17 | 0.12 | 107 | 6.96 | 4.65 |
| Watch only (no blood test) | 5 prompt/day, 7 false alert/week | 0.07 | 0.07 | 292 | 4.47 | 0.00 |
| Continuous biomarkers (v0.1 design) | 5 prompt/day, 7 false alert/week | 0.82 | 0.67 | 25 | 10.19 | 0.00 |

## Answer rate (watch + blood test)

| Answer rate | Caught (6 h) | Lead >= 15 min | False alerts / week | Prompts missed | Device failures | Caught by blood test | Caught by urgent tier |
|---|---|---|---|---|---|---|---|
| 70% | 0.02 | 0.02 | 0.79 | 0.30 | 35 | 3 | 0 |
| 60% | 0.02 | 0.02 | 0.82 | 0.40 | 33 | 2 | 0 |
| 80% | 0.02 | 0.02 | 0.78 | 0.20 | 33 | 3 | 0 |
| 40% | 0.00 | 0.00 | 0.67 | 0.60 | 28 | 0 | 0 |

## Severity at the first alert (watch + blood test)

| Answer rate | Grade exactly right | Graded too low | Severe attacks graded severe | Second-wave warnings / week |
|---|---|---|---|---|
| 70% | 0.67 | 0.33 | - | 0.01 |
| 60% | 0.50 | 0.00 | - | 0.01 |
| 80% | 1.00 | 0.00 | - | 0.01 |
| 40% | - | - | - | 0.00 |

## Model level

AUROC ranks risk scores (0.5 = chance). Watch outputs are scored on every 5-min check; blood outputs on simulated tests (severity only before attacks).

| Model | Output | AUROC | AUPRC | Positive share |
|---|---|---|---|---|
| Watch model | y_15 | 0.75 | 0.006 | 0.001 |
| Watch model | y_60 | 0.64 | 0.008 | 0.004 |
| Watch model | y_360 | 0.50 | 0.025 | 0.026 |
| HR-only watch model | y_60 | 0.59 | 0.006 | 0.004 |
| Continuous biomarkers (v0.1) | y_60 | 0.79 | 0.113 | 0.004 |
| 2-of-3 rule | y_60 | 0.54 | 0.005 | 0.004 |
| Blood model | y_60 | 0.74 | 0.221 | 0.068 |
| Blood model | sev_moderate | 0.54 | 0.708 | 0.702 |
| Blood model | sev_severe | 0.49 | 0.119 | 0.107 |
| Blood model | wave | 0.53 | 0.493 | 0.474 |

Per-person AUROC of the watch model (1 h): mean 0.62, SD 0.14, range 0.35-0.85

## Example "Why now?" explanation (watch model)

35 min before an attack, risk within 1 h = 0.08. Reasons:
- night age h
- night hr trend3
- night rr z
