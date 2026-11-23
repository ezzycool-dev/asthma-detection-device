# Results v0.3 (leave-one-person-out, semi-synthetic data)

20 people, 121 attack episodes (28% simulated as late responses). Heart rate, activity and attack timing are real (AAMOS-00); breathing rate, SpO2, histamine and S1P are synthetic, and people's responses to prompts are simulated. These numbers test the design and the code, not clinical performance.

The watch was worn for at least half of the hour before 64% of attacks (real AAMOS-00 wear time); when it is off, nothing can trigger a test.

Thresholds are tuned on separate calibration people for at most 1 non-attack test prompt per day and at most 1 false attack alert per week, at a 70% answer rate.

## Whole system, event by event

An attack is caught if an attack alert came in the 6 h before onset. Lead = time from the first alert to onset.

| System | Caught (6 h) | Caught, alert in last hour | Lead >= 15 min | Median lead (min) | False alerts / week | Test prompts / day | Non-attack prompts / day |
|---|---|---|---|---|---|---|---|
| Watch + blood test | 0.02 | 0.01 | 0.02 | 323 | 1.33 | 1.81 | 1.79 |
| Watch + blood test, 1 ng/mL histamine limit | 0.02 | 0.00 | 0.02 | 337 | 0.85 | 1.80 | 1.78 |
| HR-only watch + blood test | 0.04 | 0.00 | 0.04 | 190 | 6.14 | 2.22 | 2.19 |
| Watch only (no blood test) | 0.02 | 0.01 | 0.02 | 172 | 0.39 | 0.00 | 0.00 |
| Continuous biomarkers (v0.1 design) | 0.07 | 0.03 | 0.04 | 45 | 0.04 | 0.00 | 0.00 |
| 2-of-3 rule (HR, RR) | 0.64 | 0.06 | 0.64 | 275 | 46.48 | 0.00 | 0.00 |

## Looser alarm limits (same people, thresholds re-tuned)

| System | Limits | Caught (6 h) | Lead >= 15 min | Median lead (min) | False alerts / week | Test prompts / day |
|---|---|---|---|---|---|---|
| Watch + blood test | 3 prompt/day, 7 false alert/week | 0.23 | 0.21 | 277 | 11.98 | 4.40 |
| HR-only watch + blood test | 3 prompt/day, 7 false alert/week | 0.22 | 0.21 | 151 | 13.88 | 4.42 |
| Watch only (no blood test) | 3 prompt/day, 7 false alert/week | 0.07 | 0.07 | 285 | 24.74 | 0.00 |
| Continuous biomarkers (v0.1 design) | 3 prompt/day, 7 false alert/week | 0.82 | 0.68 | 20 | 12.21 | 0.00 |

## Answer rate (watch + blood test)

| Answer rate | Caught (6 h) | Lead >= 15 min | False alerts / week | Prompts missed | Device failures | Caught by blood test | Caught by urgent tier |
|---|---|---|---|---|---|---|---|
| 70% | 0.02 | 0.02 | 1.33 | 0.30 | 80 | 3 | 0 |
| 60% | 0.02 | 0.02 | 1.27 | 0.39 | 71 | 3 | 0 |
| 80% | 0.02 | 0.02 | 1.43 | 0.18 | 106 | 2 | 0 |
| 40% | 0.02 | 0.02 | 1.07 | 0.59 | 68 | 2 | 0 |

## Severity at the first alert (watch + blood test)

| Answer rate | Grade exactly right | Graded too low | Severe attacks graded severe | Second-wave warnings / week |
|---|---|---|---|---|
| 70% | 0.33 | 0.00 | - | 0.19 |
| 60% | 0.33 | 0.00 | - | 0.23 |
| 80% | 0.50 | 0.00 | - | 0.27 |
| 40% | 0.50 | 0.00 | - | 0.14 |

## Model level

AUROC ranks risk scores (0.5 = chance). Watch outputs are scored on every 5-min check; blood outputs on simulated tests (severity only before attacks).

| Model | Output | AUROC | AUPRC | Positive share |
|---|---|---|---|---|
| Watch model | y_15 | 0.59 | 0.001 | 0.001 |
| Watch model | y_60 | 0.58 | 0.005 | 0.004 |
| Watch model | y_360 | 0.51 | 0.025 | 0.026 |
| HR-only watch model | y_60 | 0.55 | 0.004 | 0.004 |
| Continuous biomarkers (v0.1) | y_60 | 0.72 | 0.112 | 0.004 |
| 2-of-3 rule | y_60 | 0.53 | 0.005 | 0.004 |
| Blood model | y_60 | 0.68 | 0.203 | 0.068 |
| Blood model | sev_moderate | 0.40 | 0.647 | 0.702 |
| Blood model | sev_severe | 0.48 | 0.124 | 0.107 |
| Blood model | wave | 0.50 | 0.466 | 0.474 |

Per-person AUROC of the watch model (1 h): mean 0.55, SD 0.15, range 0.24-0.74

## Example "Why now?" explanation (watch model)

15 min before an attack, risk within 1 h = 0.36. Reasons:
- breathing rate is +3.1 spreads from your normal
- your heart rate normal is still being learned
- heart rate is 91
