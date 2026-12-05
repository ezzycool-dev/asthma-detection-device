# Results v0.7 (headline numbers updated in v0.7.1, see top) (leave-one-person-out, semi-synthetic data, GINA attack labels)

## v0.7.1 update

No peak-flow inputs (the device has no meter): with a 48 h window the morning check caught **90% of 135 attacks** (89% worn, 87% with non-peak-flow evidence) at **3.2 false alarms per week** (AUROC 0.71); 24 h: 90% at 3.9. Late-reaction card calibrated to Kowal 2019 (+28% S1P): sensitivity **83%**, specificity 61% at z = 0.67. The tables below are the v0.7.0 run.

## Headline: the morning check (daily model)

One check at 07:00 each day. Each person's alert threshold is set on the OTHER people so that it catches 90% of their attacks; the person's own attacks never set it. With a 48 h warning window the model caught **90% of 135 attacks** (92% of worn attacks, 90% of attacks with non-peak-flow evidence) at **3.3 false alarms per week** (alerts on 62% of mornings; AUROC 0.71). A false alarm costs one reliever puff (ICS-formoterol).

| Warn up to (h) | Catch target | Caught | Caught, worn | Caught, non-PEF evidence | False alarms / week | Mornings with an alert | AUROC |
|---|---|---|---|---|---|---|---|
| 48 | 90% | 90% | 92% | 90% | 3.3 | 62% | 0.71 |
| 48 | 85% | 84% | 85% | 81% | 2.5 | 49% | 0.71 |
| 48 | 80% | 79% | 78% | 76% | 2.1 | 42% | 0.71 |
| 24 | 90% | 90% | 90% | 91% | 4.0 | 65% | 0.73 |
| 24 | 85% | 84% | 84% | 83% | 3.5 | 58% | 0.73 |
| 24 | 80% | 79% | 77% | 76% | 3.2 | 53% | 0.73 |

## The blood card: late-reaction prediction

One card after each yellow-zone attack (at most one per 24 h): 24.8 cards per person-year on the real AAMOS-00 attacks, plus 7.1 baseline draws in the first year (4.1 a year after). S1P above the person's baseline by more than the RCV (z = 0.67, 9% with 3 baseline draws) flags a late reaction: sensitivity **90%**, specificity 57% (simulated; 57% of attacks followed by a late response). A missed flag still leaves normal monitoring on; a false flag adds 24 h of extra monitoring.

| RCV z | Sensitivity | Specificity | Missed late / 100 cards | False flags / 100 cards |
|---|---|---|---|---|
| 0.50 | 92% | 50% | 4.6 | 21.4 |
| 0.67 | 90% | 57% | 5.7 | 18.4 |
| 0.84 | 87% | 62% | 7.3 | 16.3 |
| 1.00 | 85% | 68% | 8.6 | 13.9 |
| 1.28 | 80% | 75% | 11.5 | 10.6 |
| 1.65 | 71% | 85% | 16.4 | 6.4 |
| 1.96 | 63% | 90% | 21.1 | 4.3 |

## The hourly alert system (v0.6 flow, blood no longer gates alerts)

20 people, 136 attack episodes (35% simulated as late responses). Heart rate, activity and attack timing are real (AAMOS-00); breathing rate, SpO2, histamine S1P and peak flow are synthetic, and people's responses to prompts are simulated. These numbers test the design and the code, not clinical performance.

The watch was worn for at least half of the hour before 71% of attacks (real AAMOS-00 wear time); when it is off, nothing can trigger a test.

Overnight HR/RR change before attacks: on (size is an assumption; see configs/default.yaml).

Thresholds are tuned on separate calibration people for at most 1 non-attack test prompt per day and at most 1 false attack alert per week, at a 70% answer rate.

Baseline blood draws (onboarding + 90-day refresh, not counted in the tables): 5.5 per person-year.

## Whole system, event by event

Attacks are GINA moderate-or-worse exacerbations (labels never use the watch's own signals). An attack is caught if an attack alert came 30 min to 24 h before onset; an alert is false if no attack starts in the 24 h after it. "Worn attacks" had the watch on for at least half of the 24 h before them. Lead = time from the first alert to onset.

| System | Caught (30 min-24 h) | Caught, worn attacks | Caught, alert in last hour | Lead >= 30 min | Median lead (min) | False alerts / week | Test prompts / day | Non-attack prompts / day | PEF checks / day | Blood tests / year |
|---|---|---|---|---|---|---|---|---|---|---|
| Watch + PEF + blood test | 0.27 | 0.37 | 0.01 | 0.27 | 638 | 1.05 | 1.01 | 0.86 | 0.90 | 26 |
| GRU watch + PEF + blood test | 0.27 | 0.34 | 0.00 | 0.27 | 716 | 1.26 | 1.07 | 0.86 | 0.78 | 22 |
| Team rule + PEF + blood test | 0.18 | 0.23 | 0.01 | 0.18 | 758 | 1.00 | 0.45 | 0.39 | 0.53 | 13 |
| Watch + PEF (no blood test) | 0.26 | 0.35 | 0.00 | 0.26 | 599 | 0.97 | 1.00 | 0.85 | 0.83 | 0 |
| Watch + blood test (v0.4 flow, no PEF) | 0.17 | 0.22 | 0.00 | 0.17 | 594 | 0.83 | 1.05 | 0.90 | 0.00 | 316 |
| Watch only (no PEF, no blood test) | 0.03 | 0.04 | 0.00 | 0.03 | 388 | 0.03 | 0.00 | 0.00 | 0.00 | 0 |
| GRU watch only (no PEF, no blood test) | 0.05 | 0.07 | 0.00 | 0.05 | 740 | 0.05 | 0.00 | 0.00 | 0.00 | 0 |
| Team rule alone (no PEF, no blood test) | 0.39 | 0.48 | 0.00 | 0.39 | 975 | 4.46 | 0.00 | 0.00 | 0.00 | 0 |
| 2-of-3 rule (HR, RR) | 0.82 | 1.00 | 0.00 | 0.82 | 1360 | 43.89 | 0.00 | 0.00 | 0.00 | 0 |

## Looser alarm limits (same people, thresholds re-tuned)

Prompt limits count prompts not followed by an attack; the table shows all prompts per day.

| System | Limits | Caught (30 min-24 h) | Caught, worn attacks | Lead >= 30 min | Median lead (min) | False alerts / week | Test prompts / day | Blood tests / year |
|---|---|---|---|---|---|---|---|---|
| Watch + PEF + blood test | 3 prompt/day, 1 false alert/week | 0.52 | 0.66 | 0.52 | 875 | 5.17 | 3.44 | 59 |
| GRU watch + PEF + blood test | 3 prompt/day, 1 false alert/week | 0.54 | 0.66 | 0.54 | 928 | 7.32 | 3.75 | 55 |
| Watch + PEF (no blood test) | 3 prompt/day, 1 false alert/week | 0.54 | 0.68 | 0.54 | 998 | 4.79 | 3.39 | 0 |
| Watch + PEF + blood test | 3 prompt/day, 3 false alert/week | 0.52 | 0.66 | 0.52 | 875 | 5.17 | 3.44 | 59 |
| GRU watch + PEF + blood test | 3 prompt/day, 3 false alert/week | 0.54 | 0.66 | 0.54 | 928 | 7.32 | 3.75 | 55 |
| Watch + PEF (no blood test) | 3 prompt/day, 3 false alert/week | 0.54 | 0.68 | 0.54 | 998 | 4.79 | 3.39 | 0 |
| Watch + PEF + blood test | 5 prompt/day, 7 false alert/week | 0.60 | 0.75 | 0.60 | 1124 | 10.48 | 5.70 | 87 |
| GRU watch + PEF + blood test | 5 prompt/day, 7 false alert/week | 0.64 | 0.78 | 0.64 | 1105 | 14.05 | 5.94 | 77 |
| Watch + PEF (no blood test) | 5 prompt/day, 7 false alert/week | 0.66 | 0.82 | 0.66 | 1112 | 10.07 | 5.65 | 0 |

## Answer rate (watch + PEF + blood test)

| Answer rate | Caught (30 min-24 h) | Caught, worn attacks | Lead >= 30 min | False alerts / week | Prompts missed | Device failures | Caught by blood test | Caught by urgent tier | Caught by PEF zone | Caught by SpO2 <= 92% | Blood tests / year |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 70% | 0.27 | 0.37 | 0.27 | 1.05 | 0.30 | 3 | 0 | 11 | 24 | 0 | 26 |
| 60% | 0.22 | 0.30 | 0.22 | 0.99 | 0.40 | 8 | 0 | 10 | 19 | 0 | 23 |
| 80% | 0.26 | 0.35 | 0.26 | 1.12 | 0.20 | 8 | 0 | 12 | 24 | 0 | 29 |
| 40% | 0.24 | 0.32 | 0.24 | 0.83 | 0.60 | 4 | 0 | 13 | 19 | 0 | 19 |

## Severity at the first alert (watch + PEF + blood test)

| Answer rate | Grade exactly right | Graded too low | Severe attacks graded severe | Second-wave warnings / week |
|---|---|---|---|---|
| 70% | 1.00 | 0.00 | - | 0.31 |
| 60% | 1.00 | 0.00 | - | 0.26 |
| 80% | 0.97 | 0.03 | 0.00 | 0.35 |
| 40% | 1.00 | 0.00 | - | 0.23 |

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
| Blood model | y_60 | 0.70 | 0.230 | 0.063 |
| Blood model | sev_moderate | - | - | 1.000 |
| Blood model | sev_severe | 0.47 | 0.071 | 0.059 |
| Blood model | wave | 0.56 | 0.501 | 0.443 |

Per-person AUROC of the watch model (1 h): mean 0.65, SD 0.12, range 0.38-0.83
Per-person AUROC of the GRU watch model (1 h): mean 0.72, SD 0.09, range 0.49-0.85

## Example "Why now?" explanation (watch model)

50 min before an attack, risk within 1 h = 0.78. Reasons:
- the overnight reading is recent
- last night's breathing rate was above your normal
- breathing rate is 18
