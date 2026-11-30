# Asthma Early Warning

**Predicting asthma attacks before symptoms start, from a wearable and a prompted finger-prick blood test.**

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

A Rice University bioengineering team project. A wrist wearable (heart rate,
breathing rate, SpO2) runs all the time and decides **when** a test is worth
taking. When risk is high, the app prompts a portable finger-prick blood test
(abbieSense-style) that returns histamine and S1P, which **confirms** the
attack and **grades** its severity. This repository holds the logic and the
machine-learning pipeline:

- **Likelihood** of an attack in the next 15 minutes, 1 hour and 6 hours
- **Severity** if one is coming (moderate or worse, severe), using ATS/ERS 2009 definitions
- **Second-wave risk** after an early reaction (from S1P)
- **"Why now?"** in plain language

```mermaid
flowchart LR
    W[Wearable<br/>HR, RR, SpO2] --> M[Watch model<br/>risk vs your normal]
    M -- risk high --> P[Prompt<br/>finger-prick test]
    P --> T[Blood test<br/>histamine + S1P]
    T -- normal --> Q[Stay quiet<br/>learn your normal]
    T -- high --> A[Alert + severity<br/>second-wave check]
    A -- severe, opt-in --> E[Caregiver / EMS<br/>countdown]
```

> **Status (v0.3.1).** The code now implements the wearable + prompted
> blood test design: a watch model, a blood-test model, and a simulator that
> plays out the app (prompts, missed tests, device failures, calm tests, night
> mode) so the whole system is scored the way a user would experience it. The
> logic is in [`docs/design.md`](docs/design.md), the code map in
> [`docs/architecture.md`](docs/architecture.md), every decision in
> [`docs/decisions.md`](docs/decisions.md), sources in
> [`docs/sources.md`](docs/sources.md).

## Results (v0.3.1)

Leave-one-person-out on 20 people and 121 attack episodes: models and
thresholds never see the person they are tested on.

> **Read this first.** Heart rate, activity, wear time and attack timing are
> real (AAMOS-00). Breathing rate, SpO2, histamine, S1P and the overnight
> change before attacks are **synthetic**, and people's responses to prompts
> are simulated. These numbers test the design and the code, not clinical
> accuracy.

![Attacks caught vs prompts per day](docs/figures/fig1_prompts_vs_caught.png)

**Attacks caught (alert in the 6 h before onset), watch + blood test:**

| Prompt limit (non-attack prompts/day) | Prompts/day (all) | With overnight signal | Without |
| --- | --- | --- | --- |
| Team limit: 1/day, 1 false alert/week | ~0.9 | 9% | 2% |
| 3/day, up to 1 false alert/day | ~2.9 | **24%** | 16% |
| 4/day | ~3.8 | 25% | 19% |
| 5/day | ~4.9 | 23% | 19% |

What this shows:

- **The overnight signal helps at every setting** (+4 to +8 points) and lifts
  the watch model from AUROC 0.64 to 0.70.
- **More prompts help up to about 3 a day, then level off.** Past that, the
  limit is the watch being off (it was worn in the hour before only 64% of
  attacks) and the false-alert limit on the blood-test confirm step.
- **The blood test adds value:** at similar false alerts, watch only catches
  18%.
- **The watch must be on.** Prompts are never sent from a no-data state; an
  earlier run that allowed it overstated results.
- **Severity is not learnable yet from the blood values** (AUROC about 0.5);
  SpO2 grades severe attacks at the moment of an alert.
- The continuous implant (v0.1 design) still catches far more (71% at about
  1.6 false alerts/day), which is the price of a prompted test.

![One attack, step by step](docs/figures/fig2_attack_timeline.png)

Full tables: [`docs/results.md`](docs/results.md). Figures:
`python scripts/make_figures.py`.

## Run it

```bash
pip install -e ".[dev]"
pytest                                  # 30 tests, no data needed
# Put the AAMOS-00 CSVs in data/raw/aamos00/ (see data/README.md), then:
python scripts/run_pipeline.py --users 113 190 343 473 514 808   # quick run, a few minutes
python scripts/run_pipeline.py                                   # all 20 people, about 20 minutes
python scripts/run_pipeline.py --set synthetic.nocturnal.enabled=false --set data.out_dir=outputs_no_night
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
  models.py      LightGBM heads
  blood.py       calm tests, calm baseline, blood-test model
  app.py         the app simulated step by step, event-level scoring
  evaluate.py    ranking metrics
  alerts.py      opt-in EMS countdown logic
  explain.py     "why now?" explanations
  gru.py         GRU watch model (neural network), compared with LightGBM
  pipeline.py    leave-one-person-out testing of the whole system
scripts/run_pipeline.py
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
| Ezinne Akabueze | ML and software: this pipeline; airway model Gens 0-4 |
| Anna |Pugh Matrix |
| Ryan | Biomarker Decisions - S1P|
| Adeline | Biomarker Decisions - Histamine |
| Bolu | CAD |
| Kevin | Team member |
| Emi | Writing |

## References

- Tsang KCH et al. Home monitoring with connected mobile devices for asthma attack prediction with machine learning. *Scientific Data* 10, 370 (2023). (AAMOS-00 dataset)
- Reddel HK et al. An official ATS/ERS statement: asthma control and exacerbations. *AJRCCM* 180, 59-99 (2009).
- Ke G et al. LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS* (2017).
- McMahan B et al. Communication-efficient learning of deep networks from decentralized data. *AISTATS* (2017).

## License

Code: MIT (see [LICENSE](LICENSE)). The AAMOS-00 data is not included and
keeps its own Edinburgh DataShare license.
