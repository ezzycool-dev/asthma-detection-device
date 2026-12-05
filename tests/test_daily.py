"""v0.7 morning model: no look-ahead in app features, thresholds from other people."""

import numpy as np
import pandas as pd

from asthma_ew import daily


def test_app_features_use_only_previous_days():
    df = pd.DataFrame({"user": ["a"] * 3, "date": [4, 5, 6], "v": [1.0, 10.0, 100.0]})
    out = daily._lagged(df, ["v"], "dl_x_", last_day=8).set_index("date")
    assert np.isnan(out.loc[4, "dl_x_v_y"])          # nothing before day 4
    assert out.loc[5, "dl_x_v_y"] == 1.0              # day 5 sees day 4 only
    assert out.loc[6, "dl_x_v_y"] == 10.0             # never its own day's value
    assert out.loc[7, "dl_x_v_3d"] == np.mean([1.0, 10.0, 100.0])


def test_threshold_catches_target_share_of_other_peoples_attacks():
    # 10 attacks, each preceded by one morning with score 0.1 .. 1.0
    rows, onsets = [], {"b": []}
    for k in range(10):
        t0 = k * 10 * 1440
        rows.append({"user": "b", "t": t0, "p": (k + 1) / 10, "worn24": 1.0})
        onsets["b"].append((t0 + 600.0, True))
    res = pd.DataFrame(rows)
    thr = daily.threshold_for(res, onsets, window_h=48, target=0.9)
    caught = np.mean([r["p"] >= thr for r in rows])
    assert caught >= 0.9
