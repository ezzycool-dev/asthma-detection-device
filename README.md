# Asthma Early Warning

**Predicting asthma attacks before they start, from a Garmin watch, two quick GINA questions and a blood card for late reactions.**

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/github/1462105659.svg)](https://doi.org/10.5281/zenodo.24876087)

A Rice University bioengineering team project. A Garmin Vivoactive 6 (heart rate,
HRV, SpO2, breathing rate, sleep; read on the phone over Bluetooth) runs all
the time. **Every morning** a model that learns each person's own pattern
predicts whether an attack is likely in the next 48 hours, tuned to miss as
few attacks as possible (a false alarm costs one reliever puff). **During the
day** the watch decides when to ask the user GINA's **speech and
breathlessness questions** (no peak-flow meter): severe means rescue steps
and 911, moderate means an alert and the reliever at once, **then** a Tasso blood draw on a disposable card (home
reader, histamine and S1P) that predicts a **late reaction** hours later. The
blood card never confirms, grades or cancels an alert. This repository holds
the logic and the machine-learning pipeline:

- **Day-ahead risk** (morning model, personal retraining) and **hourly risk** (watch model)
- **Severity** from GINA symptom questions and SpO2 (GINA 2025 levels)
- **Late-reaction risk** after a moderate attack (S1P vs the person's own baseline)
- **"Why now?"** in plain language

```mermaid
flowchart LR
    W[Garmin watch<br/>HR, RR, SpO2, sleep] --> D[Morning model<br/>attack in next 48 h?]
    W --> M[Watch model<br/>risk vs your normal]
    D -- likely --> R[Reliever puff<br/>+ heads-up]
    W -- SpO2 <= 92% --> E
    M -- risk high --> P[Prompt<br/>speech + breathlessness]
    P -- fine --> Q[Stay quiet<br/>2 h]
    P -- severe --> E[Rescue steps<br/>+ 911]
    P -- moderate --> A[Alert + reliever]
    A --> C[Blood card<br/>S1P vs your baseline]
    C -- late likely --> L[24 h extra monitoring<br/>checks at 3 h and 6 h<br/>step up controller]
    C -- unlikely --> N[Normal monitoring]
```

## Highlights

- **End-to-end ML system, not just a model:** labels from real patient data,
  synthetic signal generation, personal baselines, causal feature engineering,
  two LightGBM models, a PyTorch GRU, and a simulator that plays out the app
  (prompts, peak-flow zones, blood tests, missed tests, device failures, night mode) so the whole system is
  scored the way a user would experience it.
- **Honest evaluation:** leave-one-person-out testing on 20 people and 135
  attacks, thresholds tuned on separate people, event-level metrics (attacks
  caught, warning time, false alerts) instead of accuracy on 1%-positive data.
- **Model comparison:** gradient-boosted trees vs a recurrent neural network,
  checked across three training seeds and under real wear-time gaps.
- **Built to be trusted:** "why now?" explanations for every alert, opt-in
  data sharing, no prompts from missing data, 49 tests including a
  no-look-ahead check, CI on every push.
- **Kept in step with the hardware team:** v0.5 rebuilt the app flow to match
  the team report (PEF gate, Tasso timing, continuous SpO2, the team's fixed
  rule as a comparator) and measured what each change costs.

**Stack:** Python, pandas, NumPy, LightGBM, PyTorch, scikit-learn, pytest,
GitHub Actions. Design notes: [`docs/design.md`](docs/design.md), code map:
[`docs/architecture.md`](docs/architecture.md), decisions:
[`docs/decisions.md`](docs/decisions.md), sources:
[`docs/sources.md`](docs/sources.md).

## Results (v0.7)

Leave-one-person-out on 20 people and 135-136 GINA moderate-or-worse attacks:
models and thresholds never see the person they are tested on.

> **Read this first.** Heart rate, activity, sleep, wear time, weather,
> pollen, peak-flow and inhaler logs, symptom diaries and attack timing are
> real (AAMOS-00, a Mi Band 3 fitness band). Breathing rate, SpO2, peak flow
> at the moment of a check, histamine and S1P are **synthetic**, and people's
> responses to prompts are simulated. These numbers test the design and the
> code, not clinical accuracy.

**What we report is early warning, not accuracy.** Only about 9% of mornings
come before an attack, so a device that never warns would be about 91%
"accurate" and catch nothing. We report the share of attacks warned about in
advance, and the false alarms it costs.

![Morning model: attacks caught vs false alarms](docs/figures/fig3_morning_model.png)

**The morning check (headline).** One check at 07:00, personal retraining,
the person's attack history and app data from previous days (symptom
questions, reliever puffs; v0.7.1: no peak-flow inputs, since the device has
no peak-flow meter). Each person's
threshold is set on the other people to catch 90% of their attacks.

| Warns up to | Attacks caught | Worn attacks | Attacks with non-PEF evidence | False alarms / week | AUROC |
| --- | --- | --- | --- | --- | --- |
| **48 h** | **90%** | 89% | 87% | **3.2** | 0.71 |
| 24 h | 90% | 89% | 89% | 3.9 | 0.73 |
| 48 h, 85% target | 84% | 85% | 77% | 2.7 | 0.71 |

A false alarm costs one reliever puff (ICS-formoterol). For comparison, v0.6
caught 31% at 1 false alarm a week with the same morning setup and no
personal retraining.

**The blood card (late reactions).** One card after each yellow-zone attack
flags a late reaction when S1P rises above the person's own baseline by more
than the RCV: **83% of late reactions flagged**, 61% specificity (a false flag
only adds 24 h of extra monitoring). About 25 cards per person-year on the
AAMOS-00 attacks plus 7 baseline draws in the first year. Simulated, see
limitations 20-21.

**The hourly alert system** still simulates a peak-flow check (from v0.5)
and is kept only as a comparison; it is not reported in the paper now that
the device has no peak-flow meter.

What this shows:

- **The 90% target is reachable for day-ahead warning, at a cost of about 3
  puffs a week.** Personal retraining and the person's own attack history did
  most of the work (AUROC 0.61 -> 0.71).
- **Hour-level prediction is still weak** on this data (a Mi Band 3 has no
  breathing rate or SpO2). The research question for the Garmin pilot is
  whether real breathing rate and SpO2 lift the hourly model.
- **The blood card rests on one human study:** Kowal 2019 found plasma S1P
  rose during the early response only in people who went on to a late
  reaction. A pilot should confirm it with the card itself.

![Blood card: late-reaction call](docs/figures/fig4_late_card.png)

Full tables: [`docs/results.md`](docs/results.md). Figures:
`python scripts/make_figures.py`.

## Run it

```bash
pip install -e ".[dev]"                  # add ",gru" for the PyTorch GRU
pytest                                  # 49 tests, no data needed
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
