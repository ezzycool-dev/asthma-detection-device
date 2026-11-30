# Results v0.4 (leave-one-person-out, semi-synthetic data)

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
