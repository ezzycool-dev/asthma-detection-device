# Asthma Early Warning

**Predicting asthma attacks before they start, from a wearable, a Bluetooth peak-flow check and an occasional blood test.**

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

A Rice University bioengineering team project. A research wrist wearable
(heart rate, breathing rate, continuous SpO2; benchmarked on Garmin) runs all
the time and decides **when** a check is worth doing. When risk is high, the
app asks for a **peak-flow (PEF/FEV1) check**; only a yellow action-plan zone
leads to a **Tasso+ blood test** (histamine at 20 min, S1P at 45 min), which
**confirms** the attack and **grades** its severity. A red zone or SpO2 at or
below 92% alerts at once. This repository holds the logic and the
machine-learning pipeline:

- **Likelihood** of an attack in the next 15 minutes, 1 hour and 6 hours
- **Severity** if one is coming (moderate or worse, severe), using ATS/ERS 2009 definitions
- **Second-wave risk** after an early reaction (from S1P)
- **"Why now?"** in plain language

```mermaid
flowchart LR
    W[Wearable<br/>HR, RR, SpO2] --> M[Watch model<br/>risk vs your normal]
    W -- SpO2 <= 92% --> A
    M -- risk high --> P[Prompt<br/>peak-flow check]
    P -- green --> Q[Stay quiet<br/>2 h]
    P -- red --> A
    P -- yellow --> T[Tasso blood test<br/>histamine + S1P]
    T -- normal --> R[Recheck PEF<br/>in 30 min]
    T -- high --> A[Alert + severity<br/>second-wave check]
    A -- severe, opt-in --> E[Caregiver / EMS<br/>countdown]
```

## Highlights

- **End-to-end ML system, not just a model:** labels from real patient data,
  synthetic signal generation, personal baselines, causal feature engineering,
  two LightGBM models, a PyTorch GRU, and a simulator that plays out the app
  (prompts, peak-flow zones, blood tests, missed tests, device failures, night mode) so the whole system is
  scored the way a user would experience it.
- **Honest evaluation:** leave-one-person-out testing on 20 people and 121
  attacks, thresholds tuned on separate people, event-level metrics (attacks
  caught, warning time, false alerts) instead of accuracy on 1%-positive data.
- **Model comparison:** gradient-boosted trees vs a recurrent neural network,
  checked across three training seeds and under real wear-time gaps.
- **Built to be trusted:** "why now?" explanations for every alert, opt-in
  data sharing, no prompts from missing data, 38 tests including a
  no-look-ahead check, CI on every push.
- **Kept in step with the hardware team:** v0.5 rebuilt the app flow to match
  the team report (PEF gate, Tasso timing, continuous SpO2, the team's fixed
  rule as a comparator) and measured what each change costs.

**Stack:** Python, pandas, NumPy, LightGBM, PyTorch, scikit-learn, pytest,
GitHub Actions. Design notes: [`docs/design.md`](docs/design.md), code map:
[`docs/architecture.md`](docs/architecture.md), decisions:
[`docs/decisions.md`](docs/decisions.md), sources:
[`docs/sources.md`](docs/sources.md).

## Results (v0.6)

Leave-one-person-out on 20 people and 136 attack episodes: models and
thresholds never see the person they are tested on. From v0.6 an attack is a
GINA 2025 moderate-or-worse exacerbation, and it counts as caught when an
alert comes 30 min to 24 h before it.

> **Read this first.** Heart rate, activity, sleep, wear time, weather,
> pollen and attack timing are real (AAMOS-00, a Mi Band 3 fitness band).
> Breathing rate, SpO2, peak flow at the moment of a check, histamine and S1P
> are **synthetic**, and people's responses to prompts are simulated. These
> numbers test the design and the code, not clinical accuracy.

![Attacks caught vs prompts per day](docs/figures/fig1_prompts_vs_caught.png)

**Attacks caught 30 min to 24 h ahead (70% of prompts answered):**

| System | Team limit (1 check prompt/day, 1 false alert/week) | Worn attacks only | ~3.4 check prompts/day | Blood tests / year |
| --- | --- | --- | --- | --- |
| LightGBM watch + peak flow + blood test (main) | 21% | 28% | 55% (70% of worn) | 10 + ~2 baseline |
| GRU watch + peak flow + blood test | **26%** | **35%** | 52% (66% of worn) | 8 + ~2 baseline |
| Watch + peak flow, no blood test | 26% | 35% | 54% (68% of worn) | 0 |
| Team fixed rule + peak flow + blood test | 18% | 24% | - | 6 + ~2 baseline |
| Team fixed rule alone | 39% at 4.5 false alerts/week | 48% | - | 0 |

1-hour AUROC: LightGBM 0.65, GRU 0.73 (per person 0.65 +/- 0.12 vs
0.72 +/- 0.09). Day-ahead (24-h) AUROC: 0.59.

What this shows:

- **The team's 85% target is not reached on this data.** At the team's limits
  the system warns before 21-26% of attacks (28-35% of attacks on worn days).
  With about 3 check prompts a day it warns before 55% (70% of worn attacks),
  but the test people then got about 4.6 false alerts a week: thresholds tuned
  on other people did not hold the 1-a-week limit.
- **Day-ahead prediction is the hard part.** A dedicated morning model (one
  prediction per day from the overnight signal, the last 24 h of heart rate,
  activity and sleep, and pollen / air quality) reached AUROC 0.61 and 31-33%
  of attack days at 1 false alert a week. Adding real Bluetooth peak-flow
  history did not change this (AUROC 0.60).
- **Physiology, not blood, finds the attacks.** Peak flow alone catches as many
  as peak flow plus blood test (26%). Blood tests now fit the budget: about 10
  a year plus the baseline draws, at most one a month.
- **The GRU beat LightGBM under GINA labels** (26% vs 21% at the team limit,
  and more even across people). LightGBM stays the main model until the
  wear-gap check is rerun, because in v0.4.1 the GRU fell apart when the watch
  had been off.
- **Severity cannot be graded yet.** Under GINA every labelled attack is
  moderate or worse, and only 8 of 136 are severe; the blood model cannot
  separate severe from moderate (AUROC 0.49).

![One attack, step by step](docs/figures/fig2_attack_timeline.png)

Full tables: [`docs/results.md`](docs/results.md). Figures:
`python scripts/make_figures.py`.

## Run it

```bash
pip install -e ".[dev]"                  # add ",gru" for the PyTorch GRU
pytest                                  # 38 tests, no data needed
# Put the AAMOS-00 CSVs in data/raw/aamos00/ (see data/README.md), then:
python scripts/run_pipeline.py --users 113 190 343 473 514 808   # quick run, a few minutes
python scripts/run_pipeline.py                                   # all 20 people, about 30 minutes
python scripts/run_pipeline.py --set synthetic.nocturnal.enabled=false --set data.out_dir=outputs_no_night
python scripts/gru_seeds.py --seed 11 --out outputs/gru_seed11.json   # re-train only the GRU with another seed
python scripts/make_figures.py                                   # figures from the runs above
```

Every number (windows, baseline length, alert rules, model settings) is in
[`configs/default.yaml`](configs/default.yaml).

## Repository layout

```text
src/asthma_ew/
  data.py        load AAMOS-00, 1-minute grid, signal quality
  labels.py      attack episodes and ATS/ERS severity
  synthetic.py   breathing rate, SpO2, histamine, S1P (hidden curves + what the app sees)
  baseline.py    personal baselines: rest / night / active (past 14 days only)
  features.py    causal watch features
  dataset.py     targets and sampling
  models.py      LightGBM models (watch and blood)
  blood.py       calm tests, calm baseline, blood-test model
  app.py         the app simulated step by step, event-level scoring
  evaluate.py    ranking metrics
  alerts.py      opt-in EMS countdown logic
  explain.py     "why now?" explanations
  gru.py         GRU watch model (neural network), compared with LightGBM
  pipeline.py    leave-one-person-out testing of the whole system
scripts/        run_pipeline.py, gru_seeds.py, make_figures.py
tests/           unit tests, including a no-look-ahead check
physiology/matlab/   the team's airway airflow model (Weibel Gens 0-16)
docs/            design, decisions, sources, architecture, data and limitations, privacy, results
```

## Privacy by design

Raw data never leaves the phone: the app is designed for federated learning,
where only model updates are shared. Location triggers, provider sharing and
emergency calls are **opt-in**, each explained before it turns on. See
[`docs/privacy.md`](docs/privacy.md).

## Team

| Name | Role |
| --- | --- |
| Ezinne Akabueze | ML and software: this pipeline, models, app simulator, app design |
| Anna | Pugh matrix |
| Ryan | Biomarker decisions: S1P |
| Adeline | Biomarker decisions: histamine |
| Bolu | CAD |
| Kevin | Team member |
| Emi | Writing |

## References

- Tsang KCH et al. Home monitoring with connected mobile devices for asthma attack prediction with machine learning. *Scientific Data* 10, 370 (2023). (AAMOS-00 dataset)
- Reddel HK et al. An official ATS/ERS statement: asthma control and exacerbations. *AJRCCM* 180, 59-99 (2009).
- Ke G et al. LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS* (2017).
- Cho K et al. Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP* (2014). (GRU)
- McMahan B et al. Communication-efficient learning of deep networks from decentralized data. *AISTATS* (2017).

## License

Code: MIT (see [LICENSE](LICENSE)). The AAMOS-00 data is not included and
keeps its own Edinburgh DataShare license.
