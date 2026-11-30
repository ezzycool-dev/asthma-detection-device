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

## Highlights

- **End-to-end ML system, not just a model:** labels from real patient data,
  synthetic signal generation, personal baselines, causal feature engineering,
  two LightGBM models, a PyTorch GRU, and a simulator that plays out the app
  (prompts, missed tests, device failures, night mode) so the whole system is
  scored the way a user would experience it.
- **Honest evaluation:** leave-one-person-out testing on 20 people and 121
  attacks, thresholds tuned on separate people, event-level metrics (attacks
  caught, warning time, false alerts) instead of accuracy on 1%-positive data.
- **Model comparison:** gradient-boosted trees vs a recurrent neural network,
  checked across three training seeds and under real wear-time gaps.
- **Built to be trusted:** "why now?" explanations for every alert, opt-in
  data sharing, no prompts from missing data, 33 tests including a
  no-look-ahead check, CI on every push.

**Stack:** Python, pandas, NumPy, LightGBM, PyTorch, scikit-learn, pytest,
GitHub Actions. Design notes: [`docs/design.md`](docs/design.md), code map:
[`docs/architecture.md`](docs/architecture.md), decisions:
[`docs/decisions.md`](docs/decisions.md), sources:
[`docs/sources.md`](docs/sources.md).

## Results (v0.4.1)

Leave-one-person-out on 20 people and 121 attack episodes: models and
thresholds never see the person they are tested on.

> **Read this first.** Heart rate, activity, wear time and attack timing are
> real (AAMOS-00). Breathing rate, SpO2, histamine, S1P and the overnight
> change before attacks are **synthetic**, and people's responses to prompts
> are simulated. These numbers test the design and the code, not clinical
> accuracy.

![Attacks caught vs prompts per day](docs/figures/fig1_prompts_vs_caught.png)

**Attacks caught (alert in the 6 h before onset), watch + blood test, 70% of prompts answered:**

| Watch model | Team limit (1 prompt/day, 1 false alert/week) | ~3 prompts/day | 1-h AUROC |
| --- | --- | --- | --- |
| LightGBM (main) | 9% | **24%** | 0.70 |
| GRU, 3 training seeds | 11-18% | 31-37% | 0.71-0.74 |
| LightGBM, no overnight signal | 2% | 16% | 0.64 |
| Watch only, no blood test (LightGBM) | 0% | 18% | - |
| Continuous implant (v0.1 design) | 12% | 71% (at ~1.6 false alerts/day) | 0.79 |

What this shows:

- **More prompts help up to about 3 a day, then level off** (4/day: 25%,
  5/day: 23%). Past that, the limit is the watch being off: it was worn in
  the hour before only 64% of attacks, and prompts are never sent from a
  no-data state.
- **The blood test adds value:** at similar false alerts, the watch alone
  catches 18% vs 24%.
- **The overnight signal helps at every setting** (+4 to +8 points); its size
  is an assumption, so results are shown with and without it.
- **The GRU catches more attacks in simulation but needs steady wear.** When
  the watch was off for more than a quarter of the previous 4 h, its AUROC fell
  to 0.62 while LightGBM held 0.74; it was also less consistent per person
  (0.62 +/- 0.15 vs 0.65 +/- 0.13). **LightGBM stays the main watch model**;
  the GRU is a candidate to re-test on real data.
- **Severity is not learnable yet from the blood values** (AUROC about 0.5);
  SpO2 grades severe attacks at the moment of an alert.

![One attack, step by step](docs/figures/fig2_attack_timeline.png)

Full tables: [`docs/results.md`](docs/results.md). Figures:
`python scripts/make_figures.py`.

## Run it

```bash
pip install -e ".[dev]"                  # add ",gru" for the PyTorch GRU
pytest                                  # 33 tests, no data needed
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
