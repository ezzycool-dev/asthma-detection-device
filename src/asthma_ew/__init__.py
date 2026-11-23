"""Early warning of allergy-induced asthma attacks: a wrist wearable plus a
prompted finger-prick blood test (histamine, S1P).

Pipeline (one module per step):
    data      -> load AAMOS-00 and put everything on a 1-minute grid
    labels    -> turn clinical events into mild / moderate / severe episodes (ATS/ERS)
    synthetic -> breathing rate, SpO2, histamine and S1P around real episodes
    baseline  -> personal baselines (rest / night / active) with a population prior
    features  -> causal (no look-ahead) watch features
    dataset   -> training examples and targets per prediction window
    models    -> gradient-boosted trees (LightGBM), one per output
    blood     -> calm tests, calm baseline, blood-test model
    app       -> the app simulated step by step: prompts, tests, alerts, night mode
    evaluate  -> metrics
    alerts    -> cooldown and opt-in EMS countdown helpers
    explain   -> "Why now?" explanations
    pipeline  -> leave-one-person-out testing of the whole system
"""

__version__ = "0.3.0"
