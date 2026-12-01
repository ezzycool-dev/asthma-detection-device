# Asthma Early Warning

**Predicting asthma attacks before symptoms start, from a wearable, a peak-flow check and a prompted blood test.**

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

## Results (v0.5)

Leave-one-person-out on 20 people and 121 attack episodes: models and
thresholds never see the person they are tested on.

> **Read this first.** Heart rate, activity, wear time and attack timing are
> real (AAMOS-00). Breathing rate, SpO2, peak flow, histamine, S1P and the
> overnight change before attacks are **synthetic**, and people's responses to
> prompts are simulated. These numbers test the design and the code, not
> clinical accuracy.

![Attacks caught vs prompts per day](docs/figures/fig1_prompts_vs_caught.png)

**Attacks caught (alert in the 6 h before onset), 70% of prompts answered:**

| System | Team limit (1 prompt/day, 1 false alert/week) | ~3 prompts/day | Blood tests / year (team limit) |
| --- | --- | --- | --- |
| LightGBM watch + PEF + blood test (main) | 7% | **23%** | 38 |
| GRU watch + PEF + blood test | 7% | 27% (33% at ~3.4/day) | 58 |
| Watch + PEF, no blood test | 11% | 26% | 0 |
| Team fixed rule + PEF + blood test | 6% | - | 22 |
| Team fixed rule alone | 25% at 3.9 false alerts/week | - | 0 |
| v0.4 flow (blood test every prompt, daily calm test) | 9% | 24% | ~600 |

1-h AUROC: LightGBM 0.72, GRU 0.76, team fixed rule 0.52.

What this shows:

- **The team's flow keeps the catch rate and cuts blood draws by ~15x.**
  Gating the blood test behind a yellow peak flow and dropping the daily calm
  test leaves the catch rate about where v0.4 was (7% vs 9%, 23% vs 24%)
  while blood draws fall from ~600 a year to 38. That is still ~3x the
  team's target of ~12 a year.
- **In this simulation the blood test adds little to catching attacks** (PEF
  alone: 11% / 26%). What it adds is grading: 78% of first alerts get the
  severity exactly right. Without daily calm tests the blood model has no
  personal baseline, and its severity outputs fall to chance (AUROC ~0.5).
- **The team's fixed rule is close to chance as a risk score** (AUROC 0.52);
  alone it catches 25% but with ~4 false alerts a week, 4x the team limit.
  The learned watch model is what makes the prompt budget work.
- **The GRU still catches more but needs steady wear** (v0.4.1 check: AUROC
  0.62 vs 0.74 for LightGBM when the watch was off for over a quarter of the
  last 4 h). **LightGBM stays the main watch model.**
- **Past ~3 prompts a day the catch rate levels off**: the watch was worn in
  the hour before only 64% of attacks, and nothing prompts from a no-data state.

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
