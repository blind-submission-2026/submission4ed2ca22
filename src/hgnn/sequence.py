"""Hourly-grid sequence models: GRU-D and LSTM/GRU with LOCF + missingness mask.

Grid: 120 one-hour bins covering (-24, 96] hours from onset; bin k = (k - 24, k - 23].
The state for hour h after onset is the output after bin k = h + 23; supervision and evaluation use the same
hourly states and landmarks as the graph model.
"""
import numpy as np
import torch
import torch.nn as nn

from .data import LANDMARKS

N_BINS = 120
OFFSET = 24


def build_grid(cid, t, z, n_concepts):
    k = np.clip(np.ceil(t + OFFSET).astype(np.int64) - 1, 0, N_BINS - 1)
    s = np.zeros((N_BINS, n_concepts), np.float32)
    n = np.zeros((N_BINS, n_concepts), np.float32)
    np.add.at(s, (k, cid), z)
    np.add.at(n, (k, cid), 1.0)
    m = (n > 0).astype(np.float32)
    x = np.where(m > 0, s / np.maximum(n, 1), 0.0).astype(np.float32)
    # time since last observation (hours) and LOCF value, per concept
    delta = np.zeros_like(x)
    last = np.zeros_like(x)
    for b in range(1, N_BINS):
        delta[b] = np.where(m[b - 1] > 0, 1.0, delta[b - 1] + 1.0)
        last[b] = np.where(m[b - 1] > 0, x[b - 1], last[b - 1])
    return x, m, np.minimum(delta, 48.0) / 48.0, last


class SeqDataset(torch.utils.data.Dataset):
    def __init__(self, cohort, indices):
        self.c = cohort
        self.idx = np.asarray(indices)
        self.n_states = np.array([cohort.n_states(i) for i in self.idx])
        keep = self.n_states > 0
        self.idx, self.n_states = self.idx[keep], self.n_states[keep]
        p = cohort.patients
        self.static = np.stack([p["age"].values / 100.0, p["male"].values], axis=1).astype(np.float32)
        self.y = p["y"].values.astype(np.float32)
        self.elig = p[[f"elig_{L}" for L in LANDMARKS]].values

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        x, m, d, last = build_grid(*self.c.events(i), self.c.n_concepts)
        ev = np.full(N_BINS, -1, np.int64)
        for j, L in enumerate(LANDMARKS):
            if self.elig[i, j] and L <= self.n_states[k]:
                ev[L + OFFSET - 1] = j
        sup = np.zeros(N_BINS, np.float32)
        sup[OFFSET:OFFSET + self.n_states[k]] = 1.0
        return (torch.from_numpy(x), torch.from_numpy(m), torch.from_numpy(d), torch.from_numpy(last),
                torch.from_numpy(self.static[i]), torch.tensor(self.y[i]), torch.from_numpy(sup),
                torch.from_numpy(ev), torch.tensor(i))


class GRUD(nn.Module):
    def __init__(self, n_in, hidden=128, dropout=0.2):
        super().__init__()
        self.gx = nn.Parameter(torch.zeros(n_in))
        self.bx = nn.Parameter(torch.zeros(n_in))
        self.gh = nn.Linear(n_in, hidden)
        self.cell = nn.GRUCell(2 * n_in + 2, hidden)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.hidden = hidden

    def forward(self, x, m, d, last, static):
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden)
        outs = []
        for t in range(T):
            gx = torch.exp(-torch.relu(self.gx * d[:, t] + self.bx))
            xh = m[:, t] * x[:, t] + (1 - m[:, t]) * gx * last[:, t]  # empirical mean of z is 0
            h = h * torch.exp(-torch.relu(self.gh(d[:, t])))
            h = self.cell(torch.cat([xh, m[:, t], static], dim=1), h)
            outs.append(h)
        return self.head(torch.stack(outs, 1)).squeeze(-1)


class LOCFRNN(nn.Module):
    def __init__(self, n_in, hidden=128, dropout=0.2, cell="lstm"):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(2 * n_in + 2, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, m, d, last, static):
        xl = torch.where(m > 0, x, last)
        s = static.unsqueeze(1).expand(-1, x.shape[1], -1)
        out, _ = self.rnn(torch.cat([xl, m, s], dim=2))
        return self.head(out).squeeze(-1)
