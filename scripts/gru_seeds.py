"""Re-train only the GRU watch model with another training seed and re-score it
(same people, same folds, same blood model and thresholds procedure as run_lopo).

    python scripts/gru_seeds.py --seed 11 --out outputs/gru_seed11.json
"""
from __future__ import annotations

import argparse, copy, json, pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asthma_ew import blood, features  # noqa: E402
from asthma_ew.config import load_config  # noqa: E402
from asthma_ew.evaluate import minute_metrics  # noqa: E402
from asthma_ew.gru import WatchGRU  # noqa: E402
from asthma_ew.models import TreeModel  # noqa: E402
from asthma_ew.pipeline import blood_predictions, limit_name, prepare, run_person, timeline, tune, worn  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=None, help="pickled prepare() output to reuse")
a = ap.parse_args()

import torch  # noqa: E402
torch.set_num_threads(1)
cfg = load_config(None)
root = Path(__file__).resolve().parents[1]
data = pickle.load(open(a.data, "rb")) if a.data else prepare(cfg, str(root / cfg["data"]["raw_dir"]), log=lambda *x: None)
gcfg = copy.deepcopy(cfg); gcfg["gru"]["seed"] = a.seed
users = sorted(data); head = cfg["alerts"]["risk_head"]; ans = cfg["adherence"]["answer_rate"]
rng = np.random.default_rng(cfg["seed"])
lims = [cfg["alerts"]["limits"], cfg["alerts"]["looser_limits"][0]]
scores, preds = [], []
t0 = time.time()
for u in users:
    others = [v for v in users if v != u]
    n_cal = max(2, int(round(len(others) * cfg["alerts"]["calibration_share"])))
    calib = [int(v) for v in rng.choice(others, size=n_cal, replace=False)]
    fit = [v for v in others if v not in calib]
    cols = features.feature_columns(data[fit[0]].train, "watch")
    b_cols = blood.blood_columns(data[fit[0]].events["main"], cols)
    m_blood = TreeModel(cfg, b_cols, heads=blood.BLOOD_HEADS).fit(
        pd.concat([data[v].events["main"] for v in fit], ignore_index=True))
    m_gru = WatchGRU(gcfg).fit([data[v].test for v in fit])
    p = {v: m_gru.predict(data[v].test)[f"p_{head}"].to_numpy() for v in calib + [u]}
    bp = {v: blood_predictions(m_blood, data[v], cfg, ans, None) for v in calib + [u]}
    for lim in lims:
        thr = tune([(timeline(data[v], p[v], bp[v]), data[v]) for v in calib], cfg, "system", lim)
        r = run_person(timeline(data[u], p[u], bp[u]), data[u], cfg, thr, ans, "system", 2)
        scores.append({"user": int(u), "limits": limit_name(lim), "caught": r["caught_6h"],
                       "n": r["n_attacks"], "false_alerts": r["false_alerts"], "prompts": r["prompts"], "days": r["days"]})
    r = data[u].test
    w = worn(r)
    preds.append(pd.DataFrame({"y": r[head].to_numpy()[w], "p": p[u][w]}))
    print(f"seed {a.seed} user {u} done {time.time()-t0:.0f}s", flush=True)
pp = pd.concat(preds)
out = {"seed": a.seed, "auroc": minute_metrics(pp["y"], pp["p"])["auroc"]}
for lim in lims:
    s = [x for x in scores if x["limits"] == limit_name(lim)]
    out[limit_name(lim)] = {"caught": sum(x["caught"] for x in s) / sum(x["n"] for x in s),
                            "false_alerts_per_week": 7 * sum(x["false_alerts"] for x in s) / sum(x["days"] for x in s),
                            "prompts_per_day": sum(x["prompts"] for x in s) / sum(x["days"] for x in s)}
json.dump(out, open(a.out, "w"), indent=2)
print(json.dumps(out, indent=2))
