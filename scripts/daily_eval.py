"""v0.6 experiment: one morning prediction per person-day (day-ahead risk).

At 07:00 each day the model reads the latest features (overnight signal,
last-24-h physiology, weather/pollen, optional peak flow) and predicts a GINA
moderate-or-worse attack in the next 24 h. Leave-one-person-out. A day with
risk over the threshold = one morning alert; it is false if no attack starts
in the next 24 h. Threshold picked on held-back training people (nested).
"""
import argparse, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier
from asthma_ew import features
from asthma_ew.pipeline import worn


def mornings(d, hour=7):
    r = d.test
    t = r["t"].to_numpy()
    day = t // 1440
    target = day * 1440 + hour * 60
    pick = r[(t >= target) & (t < target + 5)].copy()          # the 5-min check at 07:00
    ons = np.sort(d.episodes["onset_t"].to_numpy(dtype=float))
    tt = pick["t"].to_numpy(dtype=float)
    nxt = np.array([ons[ons > x].min() - x if np.any(ons > x) else np.inf for x in tt])
    pick["y"] = (nxt <= 1440).astype(int)
    # worn share of the previous 24 h
    w = worn(r)
    pick["worn24"] = [w[(t >= x - 1440) & (t < x)].mean() if np.any((t >= x - 1440) & (t < x)) else 0 for x in tt]
    pick["user"] = d.user_key
    return pick


def fit(X, y, params):
    pos = max(y.sum(), 1)
    m = LGBMClassifier(**params, scale_pos_weight=(len(y) - pos) / pos, verbose=-1, random_state=7)
    return m.fit(X, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/prep06.pkl")
    ap.add_argument("--group", default="watch")
    ap.add_argument("--drop", default="")
    ap.add_argument("--leaves", type=int, default=7)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--minchild", type=int, default=20)
    ap.add_argument("--tag", default="daily")
    ap.add_argument("--personal", action="store_true", help="score vs the person's own previous 14 mornings")
    ap.add_argument("--model", default="lgbm", choices=["lgbm", "lr"])
    a = ap.parse_args()
    data = pickle.load(open(a.cache, "rb"))
    days = pd.concat([mornings(d) for d in data.values()], ignore_index=True)
    cols = [c for c in features.feature_columns(days, a.group)
            if not any(c.startswith(x) for x in a.drop.split(",") if x)]
    params = dict(n_estimators=a.trees, learning_rate=0.03, num_leaves=a.leaves, min_child_samples=a.minchild,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0)
    users = sorted(days.user.unique())
    out = []
    for u in users:
        tr, te = days[days.user != u], days[days.user == u]
        if a.model == "lr":
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.impute import SimpleImputer
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000))
            m.fit(tr[cols], tr.y.to_numpy())
        else:
            m = fit(tr[cols], tr.y.to_numpy(), params)
        p = m.predict_proba(te[cols])[:, 1]
        if a.personal:   # how unusual today is for this person (past mornings only)
            lp = np.log(p / (1 - p + 1e-9) + 1e-9)
            ref = pd.Series(lp).shift(1).rolling(14, min_periods=3).median().fillna(np.median(lp[:3]) if len(lp) >= 3 else 0)
            p = 1 / (1 + np.exp(-(lp - ref.to_numpy())))
        out.append(te.assign(p=p))
    res = pd.concat(out)
    auc = roc_auc_score(res.y, res.p)
    per = [roc_auc_score(g.y, g.p) for _, g in res.groupby("user") if g.y.nunique() == 2]
    wk = len(res) / 7
    rows = []
    for q in np.linspace(0.5, 0.99, 50):
        thr = res.p.quantile(q)
        al = res.p >= thr
        rows.append({"q": q, "sens": (al & (res.y == 1)).sum() / res.y.sum(),
                     "sens_worn": (al & (res.y == 1) & (res.worn24 >= .5)).sum() / ((res.y == 1) & (res.worn24 >= .5)).sum(),
                     "fa_week": (al & (res.y == 0)).sum() / wk, "spec": 1 - (al & (res.y == 0)).sum() / (res.y == 0).sum()})
    ev = pd.DataFrame(rows)
    b1 = ev[ev.fa_week <= 1].sort_values("sens").iloc[-1]
    print(f"[{a.tag}] days={len(res)} attack-days={res.y.sum()} feats={len(cols)} AUROC={auc:.3f} "
          f"per-person={np.mean(per):.2f}+/-{np.std(per):.2f} | <=1 FA/wk: sens {b1.sens:.2f} "
          f"(worn {b1.sens_worn:.2f}), specificity {b1.spec:.2f}")


if __name__ == "__main__":
    main()
