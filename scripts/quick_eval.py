"""Fast watch-model experiments (v0.6): leave-one-person-out LightGBM only.

Scores the day-ahead question the team set: is a GINA moderate-or-worse attack
warned 30 min to 24 h ahead, at no more than 1 false alarm a week? Alerts fire
when the risk crosses a threshold (then 24 h quiet); an alert is false if no
attack starts within 24 h after it. The threshold is picked on the pooled test
predictions here (optimistic, for comparing ideas fast); run_pipeline.py tunes
it on held-back people instead.
"""
import argparse, json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sklearn.metrics import roc_auc_score
from asthma_ew.config import load_config
from asthma_ew import features
from asthma_ew.models import TreeModel
from asthma_ew.pipeline import worn


def events(people, p_col, horizon=1440, lead=30, refractory=1440):
    """Per threshold: attacks caught, worn-attack catch rate, false alarms per week."""
    out = []
    allp = np.concatenate([d["p"] for d in people.values()])
    for q in np.linspace(0.80, 0.9995, 60):
        thr = np.quantile(allp, q)
        caught = n = caught_w = n_w = false = c_np = n_np = 0
        days = 0.0
        for d in people.values():
            t, p, w = d["t"], d["p"], d["worn"]
            days += len(t) * 5 / 1440
            alerts, last = [], -1e18
            for ti, pi, wi in zip(t, p, w):
                if wi and pi >= thr and ti - last >= refractory:
                    alerts.append(ti); last = ti
            alerts = np.array(alerts)
            for o, wf, npf in zip(d["onsets"], d["worn24"], d["nonpef"]):
                hit = len(alerts) and np.any((alerts >= o - horizon) & (alerts <= o - lead))
                n += 1; caught += bool(hit)
                if npf: n_np += 1; c_np += bool(hit)
                if wf: n_w += 1; caught_w += bool(hit)
            for a in alerts:
                false += not np.any((d["onsets"] >= a - 60) & (d["onsets"] <= a + horizon))
        out.append({"q": q, "thr": thr, "sens": caught / max(n, 1), "sens_worn": caught_w / max(n_w, 1),
                    "fa_week": false / days * 7, "n": n, "n_worn": n_w, "sens_nonpef": c_np / max(n_np, 1), "n_nonpef": n_np})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/prep06.pkl")
    ap.add_argument("--head", default="y_1440")
    ap.add_argument("--drop", default="", help="comma list of feature prefixes to drop")
    ap.add_argument("--set", action="append", default=[], help="model.key=value")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--group", default="watch")
    a = ap.parse_args()
    cfg = load_config()
    for kv in a.set:
        k, v = kv.split("=", 1); sec, key = k.split(".")
        cfg[sec][key] = json.loads(v)
    data = pickle.load(open(a.cache, "rb"))
    users = sorted(data)
    cols = features.feature_columns(data[users[0]].train, a.group)
    drops = [x for x in a.drop.split(",") if x]
    cols = [c for c in cols if not any(c.startswith(x) for x in drops)]
    t0 = time.time()
    people, aucs, rows = {}, [], []
    for u in users:
        tr = pd.concat([data[v].train for v in users if v != u], ignore_index=True)
        tr = tr[worn(tr)]
        m = TreeModel(cfg, cols, heads=[a.head]).fit(tr)
        r = data[u].test
        p = m.predict(r)[f"p_{a.head}"].to_numpy()
        w = worn(r)
        t = r["t"].to_numpy()
        ons = data[u].episodes["onset_t"].to_numpy(dtype=float)
        worn24 = [w[(t >= o - 1440) & (t < o)].mean() >= 0.5 if np.any((t >= o - 1440) & (t < o)) else False for o in ons]
        people[u] = {"t": t, "p": p, "worn": w, "onsets": ons, "worn24": np.array(worn24),
                     "nonpef": data[u].episodes["non_pef_evidence"].to_numpy(bool)}
        rows.append(pd.DataFrame({"y": r[a.head].to_numpy()[w], "p": p[w], "u": u}))
    allr = pd.concat(rows)
    auc = roc_auc_score(allr.y, allr.p)
    per = [roc_auc_score(g.y, g.p) for _, g in allr.groupby("u") if g.y.nunique() == 2]
    ev = events(people, "p")
    best = ev[ev.fa_week <= 1.0].sort_values("sens", ascending=False).head(1)
    best3 = ev[ev.fa_week <= 3.0].sort_values("sens", ascending=False).head(1)
    print(f"[{a.tag}] head={a.head} feats={len(cols)} AUROC={auc:.3f} per-person={np.mean(per):.2f}+/-{np.std(per):.2f} "
          f"| <=1 FA/wk: caught {best.sens.iloc[0]:.2f} (worn {best.sens_worn.iloc[0]:.2f}, n={best.n.iloc[0]}/{best.n_worn.iloc[0]}) "
          f"non-PEF attacks {best.sens_nonpef.iloc[0]:.2f} (n={best.n_nonpef.iloc[0]}) "
          f"| <=3 FA/wk: caught {best3.sens.iloc[0]:.2f} (worn {best3.sens_worn.iloc[0]:.2f}) [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
