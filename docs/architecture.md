# Architecture

How the v0.2 design ([design.md](design.md)) maps onto the code (v0.4).
The decisions behind each choice are in [decisions.md](decisions.md).

## Device, as the code sees it

| Part | What the code receives | Where it comes from here |
| --- | --- | --- |
| Wrist wearable | HR every minute, activity, sleep | Real (AAMOS-00 Mi Band 3) |
| Wrist wearable | Breathing rate every minute | Synthetic |
| Wrist wearable | SpO2: background readings while still (~every 30 min), on-demand readings | Synthetic |
| Finger-prick blood test | 2 values per test (histamine, S1P), plus a start timestamp | Synthetic curves, read only when a simulated test is started |

## Pipeline (one step per module)

| Step | Module | What happens |
| --- | --- | --- |
| 1 | `data.py` | Load AAMOS-00, build a gap-free 1-minute grid per person, score signal quality, mark asleep / active |
| 2 | `labels.py` | Turn inhaler, peak flow and questionnaires into dated attack episodes with ATS/ERS severity |
| 3 | `synthetic.py` | Breathing rate, SpO2, histamine and S1P around real attacks (early and late responses), decoy histamine blips, exercise S1P rise, sparse SpO2 readings |
| 4 | `baseline.py` | Personal normal per signal from the previous 14 days only: HR and RR per state (rest, night, active), SpO2 per day/night; blended with a population prior while data builds up; attacks and 48 h after excluded |
| 5 | `features.py` | Causal watch features: z-score and % change from your normal, rate of change, variability, thresholds, SpO2 latest value and age, exercise recovery, sleep, profile |
| 6 | `dataset.py` | Watch targets (attack within 15 min / 1 h / 6 h); drop minutes during attacks; thin quiet minutes for training |
| 7 | `models.py` | One LightGBM classifier per output, class-weighted |
| 8 | `blood.py` | Daily calm tests and the calm baseline; blood-model inputs (each value vs your calm level, detection-limit flag, exercise flag, watch features); blood targets (attack within 1 h, moderate+, severe, second wave in 1-8 h) |
| 9 | `app.py` | The app played out every 5 minutes: risk tiers, on-demand SpO2, prompts, missed tests, device failures and re-prompt, result after 10 min, confirm / normal, retest on clash, quiet period, cooldown, second test, urgent tier, night mode and morning check-in; event-level scoring |
| 10 | `pipeline.py` | Leave-one-person-out: train on FIT people, tune thresholds on CALIBRATION people, score the held-out person; comparators |
| 11 | `explain.py` | Top contributing features as plain-language "why now" |
| - | `alerts.py`, `rules.py`, `evaluate.py` | EMS countdown helper, the 2-of-3 rule, ranking metrics |

## How the two models fit together

```mermaid
flowchart LR
    W[Watch features<br/>every 5 min] --> WM[Watch model<br/>risk 15 min / 1 h / 6 h]
    WM -- tier --> APP[App simulator]
    APP -- prompt answered --> BT[Blood test<br/>histamine + S1P]
    BT --> BM[Blood model<br/>confirm, moderate+, severe, second wave]
    W --> BM
    BM --> APP
    APP --> OUT[Alerts, prompts, grades<br/>scored per attack]
```

The watch model never sees histamine or S1P (they only exist when a test is
taken). The blood model sees the two test values plus the watch features at
the moment of the test.

## Thresholds

Tuned per fold on calibration people (never the test person), at a 70%
answer rate:

1. High-risk threshold: the lowest one with at most 1 prompt per day that is
   not followed by an attack.
2. Confirm threshold: the lowest one with at most 1 false attack alert per week.

Rising tier = half the high threshold. Severity grade = the higher of the
blood model's grade and the SpO2 grade (< 95% moderate, < 92% severe).

## Comparators

| System | What it shows |
| --- | --- |
| GRU watch + blood test | A recurrent neural network (`gru.py`) in place of the LightGBM watch model |
| HR-only watch + blood test | What breathing rate and SpO2 add to the trigger |
| Watch only (no blood test) | What the blood test adds |
| 2-of-3 rule (HR, RR) | The team's original rule |
| Continuous biomarkers (v0.1 design) | What we gave up by moving from an implant to a prompted test |

## Roadmap

- Replace synthetic biomarkers with bench data from the sensor subteam
- Learn from one-tap feedback and normal tests (personalized retraining)
- On-device inference and a federated training prototype
