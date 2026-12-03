"""Watch GRU: a shallow recurrent neural network that reads the last few hours
of watch signals and predicts the same attack-likelihood outputs as the
LightGBM watch model (y_15, y_60, y_360).

Why a GRU: the tree model sees one moment at a time, summarized by hand-made
features (z-scores, rates of change, variability). A GRU reads the recent
sequence itself, so it can pick up patterns over time that those summaries
miss. It is kept shallow (one layer, 32 units) because the dataset is small.

Inputs (same rules as the tree watch model: no biomarkers):
  sequence  the last `window_steps` 5-minute checks (default 48 = 4 h) of
            HR and RR (z-score vs personal baseline, 15-min rate of change,
            1-h variability), SpO2 (z-score, age of the reading), activity,
            sleep and night flags. HR and RR channels are multiplied by
            their quality score, so a missing or noisy stream contributes
            little. A "present" channel marks checks with no data.
  static    last night's sleep HR/RR summary, last-24-h physiology and pollen / air quality.

Training uses the 5-minute checks of the training people, only where the
watch is worn (as for the tree model). Quiet checks far from an attack are
thinned to speed up training; every check in the 6 h before an attack is
kept. Positive examples are weighted by (negatives / positives) per output.

Explanations: `explain()` gives the same kind of "why now?" reasons as the
tree model by occlusion: each signal group is blanked out over the window
and the drop in predicted risk shows how much that group pushed the risk up.

Adopted only if it beats the tree watch model under the same
leave-one-person-out testing (docs/decisions.md).

Requires the optional dependency:  pip install -e ".[gru]"
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
except ImportError:  # torch is optional
    torch = None
    nn = None

from .models import LIKELIHOOD_HEADS

SEQ_Z = ["hr_z", "rr_z", "hr_rate_15", "rr_rate_15", "hr_sd60", "rr_sd60"]   # multiplied by quality
SEQ_OTHER = ["spo2_z", "ctx_active", "ctx_asleep", "ctx_night"]
STATIC = ["night_hr_z", "night_hr_p25_z", "night_rr_z", "night_hr_trend3",
          # v0.6: day-scale physiology and the day's pollen / air quality; profile dropped
          "day_hr_z24", "day_hr_z24_trend", "day_steps24_rel", "day_active24_rel", "day_asleep24_rel",
          "env_pollen_max", "env_pollen_max_d1", "env_aqi", "env_pm2_5", "env_temperature_d1", "env_humidity"]
STEP_MIN = 5


def _sequence_matrix(df: pd.DataFrame) -> np.ndarray:
    """Per-row channels for one person's 5-minute checks, cleaned and scaled."""
    q_hr = df["hr_q"].fillna(0).clip(0, 1).to_numpy()
    q_rr = df["rr_q"].fillna(0).clip(0, 1).to_numpy()
    cols = []
    for c in SEQ_Z:
        v = np.nan_to_num(df[c].to_numpy(dtype=float), nan=0.0)
        v = np.clip(v / (10.0 if ("rate" in c or "sd60" in c) else 1.0), -6, 6)
        cols.append(v * (q_hr if c.startswith("hr") else q_rr))
    for c in SEQ_OTHER:
        cols.append(np.clip(np.nan_to_num(df[c].to_numpy(dtype=float), nan=0.0), -6, 6))
    age = df["spo2_age"].to_numpy(dtype=float)
    cols.append(np.where(np.isfinite(age), np.minimum(age, 240) / 240, 1.0))
    cols.append(np.log1p(np.nan_to_num(df["ctx_steps10"].to_numpy(dtype=float), nan=0.0).clip(0)) / 7)
    cols.append(df["hr_value"].notna().to_numpy(dtype=float))          # watch worn
    cols.append(q_hr)
    return np.column_stack(cols).astype(np.float32)


N_SEQ = len(SEQ_Z) + len(SEQ_OTHER) + 4 + 1   # + SpO2 age, steps, worn, quality, present

# signal groups for explanations: (label, sequence channel indexes, static column indexes)
GROUPS = [
    ("heart rate", [0, 2, 4], []),
    ("breathing rate", [1, 3, 5], []),
    ("blood oxygen (SpO2)", [6, 10], []),
    ("activity and sleep", [7, 8, 9, 11], []),
    ("last night's sleep heart rate and breathing", [], [0, 1, 2, 3]),
    ("the last 24 h of heart rate, activity and sleep", [], [4, 5, 6, 7, 8]),
    ("pollen and air quality", [], [9, 10, 11, 12, 13, 14]),
]


def _person_arrays(df: pd.DataFrame, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Regular 5-min grid for one person (gaps = zeros with present = 0), padded at the
    start by `window - 1` empty steps. Returns (grid, position of each row in the grid)."""
    t = df["t"].to_numpy()
    k = ((t - t.min()) // STEP_MIN).astype(int)
    grid = np.zeros((window - 1 + k.max() + 1, N_SEQ), dtype=np.float32)
    pos = k + window - 1
    grid[pos, :-1] = _sequence_matrix(df)
    grid[pos, -1] = 1.0
    return grid, pos


if nn is not None:

    class _Net(nn.Module):
        def __init__(self, n_seq: int, n_static: int, hidden: int, n_heads: int, dropout: float):
            super().__init__()
            self.gru = nn.GRU(n_seq, hidden, num_layers=1, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden + n_static, hidden), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(hidden, n_heads))

        def forward(self, seq, static):
            _, h = self.gru(seq)
            return self.head(torch.cat([h[-1], static], dim=1))


class WatchGRU:
    """Same role as the tree watch model: fit(training frames) / predict(one person's frame)."""

    def __init__(self, cfg: dict, heads: list[str] | None = None):
        if torch is None:
            raise ImportError('The GRU needs torch: pip install -e ".[gru]"')
        g = cfg.get("gru", {})
        self.cfg = cfg
        self.heads = heads or LIKELIHOOD_HEADS
        self.window = int(g.get("window_steps", 48))
        self.hidden = int(g.get("hidden", 32))
        self.epochs = int(g.get("epochs", 6))
        self.batch = int(g.get("batch_size", 512))
        self.lr = float(g.get("learning_rate", 1e-3))
        self.dropout = float(g.get("dropout", 0.2))
        self.quiet_keep = float(g.get("quiet_keep", 0.25))
        self.seed = int(g.get("seed", cfg.get("seed", 0)))
        self.static_mean = self.static_sd = None
        self.net = None

    def _static(self, df: pd.DataFrame) -> np.ndarray:
        s = np.nan_to_num(df.reindex(columns=STATIC).to_numpy(dtype=float), nan=0.0)
        return np.clip((s - self.static_mean) / self.static_sd, -6, 6).astype(np.float32)

    def _windows(self, grid: np.ndarray, pos: np.ndarray) -> np.ndarray:
        return grid[pos[:, None] + np.arange(-self.window + 1, 1)[None, :]]

    def fit(self, frames: list[pd.DataFrame]) -> "WatchGRU":
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        s = np.nan_to_num(pd.concat([f.reindex(columns=STATIC) for f in frames]).to_numpy(dtype=float), nan=0.0)
        self.static_mean, self.static_sd = s.mean(0), s.std(0) + 1e-6   # scaling fixed on training people
        seqs, stats, ys = [], [], []
        for df in frames:
            df = df.reset_index(drop=True)
            grid, pos = _person_arrays(df, self.window)
            near = (df["time_to_onset"] <= self.cfg["targets"]["near_attack_min"]).to_numpy()
            keep = df["hr_value"].notna().to_numpy() & (near | (rng.random(len(df)) < self.quiet_keep))
            seqs.append(self._windows(grid, pos[keep]))
            stats.append(self._static(df.loc[keep]))
            ys.append(df.loc[keep, self.heads].to_numpy(dtype=np.float32))
        X, S, Y = (torch.from_numpy(np.concatenate(a)) for a in (seqs, stats, ys))
        pos_w = ((len(Y) - Y.sum(0)) / Y.sum(0).clamp(min=1)).clamp(max=500)
        self.net = _Net(X.shape[2], S.shape[1], self.hidden, len(self.heads), self.dropout)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        self.net.train()
        for _ in range(self.epochs):
            order = torch.from_numpy(rng.permutation(len(X)))
            for i in range(0, len(X), self.batch):
                b = order[i:i + self.batch]
                opt.zero_grad()
                loss = loss_fn(self.net(X[b], S[b]), Y[b])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
        self.n_train = len(X)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.reset_index(drop=True)
        grid, pos = _person_arrays(df, self.window)
        S = torch.from_numpy(self._static(df))
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(df), 4096):
                X = torch.from_numpy(self._windows(grid, pos[i:i + 4096]))
                out.append(torch.sigmoid(self.net(X, S[i:i + 4096])).numpy())
        p = np.concatenate(out) if out else np.zeros((0, len(self.heads)), dtype=np.float32)
        return pd.DataFrame(p, columns=[f"p_{h}" for h in self.heads])

    def explain(self, df: pd.DataFrame, rows: list[int], head: str = "y_60", top: int = 3) -> list[list[tuple[str, float]]]:
        """For each requested row, the signal groups that raised the predicted risk most
        (risk with everything minus risk with that group blanked), largest first."""
        df = df.reset_index(drop=True)
        grid, pos = _person_arrays(df, self.window)
        k = self.heads.index(head)
        X = torch.from_numpy(self._windows(grid, pos[rows]))
        S = torch.from_numpy(self._static(df.loc[rows]))
        self.net.eval()
        out = []
        with torch.no_grad():
            base = torch.sigmoid(self.net(X, S))[:, k]
            drops = []
            for _, seq_idx, stat_idx in GROUPS:
                Xo, So = X.clone(), S.clone()
                if seq_idx:
                    Xo[:, :, seq_idx] = 0.0
                if stat_idx:
                    So[:, stat_idx] = 0.0
                drops.append((base - torch.sigmoid(self.net(Xo, So))[:, k]).numpy())
        for i in range(len(rows)):
            ranked = sorted(((GROUPS[g][0], float(drops[g][i])) for g in range(len(GROUPS))), key=lambda x: -x[1])
            out.append([r for r in ranked[:top] if r[1] > 0])
        return out

