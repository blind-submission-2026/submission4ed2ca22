"""STraTS-style triplet Transformer (Tipirneni & Reddy, ACM TKDD 2022) adapted to landmark prediction.

Input at prediction hour h: all (time, concept, value) triplets with -24 <= t <= h (the shared window),
times expressed as hours before h, truncated to the most recent MAX_LEN triplets.
Triplet embedding = concept embedding + CVE(value) + CVE(time); Transformer encoder; attention-fusion pooling;
concatenated with a demographics embedding.
Training samples one random supervised hour per patient per epoch; evaluation uses every eligible landmark.
"""
import numpy as np
import torch
import torch.nn as nn

from .data import LANDMARKS

MAX_LEN = 880


def triplets(cid, t, z, h):
    m = t <= h
    cid, t, z = cid[m][-MAX_LEN:], t[m][-MAX_LEN:], z[m][-MAX_LEN:]
    return cid, (h - t).astype(np.float32), z


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, cohort, indices, seed=0):
        self.c, self.idx = cohort, np.asarray(indices)
        self.n_states = np.array([cohort.n_states(i) for i in self.idx])
        keep = self.n_states > 0
        self.idx, self.n_states = self.idx[keep], self.n_states[keep]
        p = cohort.patients
        self.static = np.stack([p["age"].values / 100.0, p["male"].values], 1).astype(np.float32)
        self.y = p["y"].values.astype(np.float32)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        h = float(self.rng.integers(1, self.n_states[k] + 1))
        return (*triplets(*self.c.events(i), h), h, self.static[i], self.y[i], i, -1)


class EvalSet(torch.utils.data.Dataset):
    def __init__(self, cohort, indices):
        self.c = cohort
        p = cohort.patients
        self.items = [(i, j) for i in indices for j, L in enumerate(LANDMARKS) if p[f"elig_{L}"].values[i]]
        self.static = np.stack([p["age"].values / 100.0, p["male"].values], 1).astype(np.float32)
        self.y = p["y"].values.astype(np.float32)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, j = self.items[k]
        h = float(LANDMARKS[j])
        return (*triplets(*self.c.events(i), h), h, self.static[i], self.y[i], i, j)


def collate(batch):
    n = max(1, max(len(b[0]) for b in batch))
    B = len(batch)
    cid = torch.zeros(B, n, dtype=torch.long)
    t = torch.zeros(B, n)
    v = torch.zeros(B, n)
    pad = torch.ones(B, n, dtype=torch.bool)
    for k, b in enumerate(batch):
        L = len(b[0])
        cid[k, :L] = torch.from_numpy(b[0])
        t[k, :L] = torch.from_numpy(b[1])
        v[k, :L] = torch.from_numpy(b[2])
        pad[k, :L] = False
    h = torch.tensor([b[3] for b in batch])
    st = torch.from_numpy(np.stack([b[4] for b in batch]))
    y = torch.tensor([b[5] for b in batch])
    idx = torch.tensor([b[6] for b in batch])
    lm = torch.tensor([b[7] for b in batch])
    return cid, t, v, pad, h, st, y, idx, lm


class CVE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, int(d ** 0.5)), nn.Tanh(), nn.Linear(int(d ** 0.5), d, bias=False))

    def forward(self, x):
        return self.net(x.unsqueeze(-1))


class STraTS(nn.Module):
    def __init__(self, n_concepts, d=64, layers=2, heads=4, dropout=0.2):
        super().__init__()
        self.cemb = nn.Embedding(n_concepts, d)
        self.vemb, self.temb = CVE(d), CVE(d)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.fuse = nn.Sequential(nn.Linear(d, 2 * d), nn.Tanh(), nn.Linear(2 * d, 1, bias=False))
        self.demo = nn.Sequential(nn.Linear(3, 2 * d), nn.Tanh(), nn.Linear(2 * d, d))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d, 1))

    def forward(self, cid, t, v, pad, h, static):
        e = self.cemb(cid) + self.vemb(v) + self.temb(t / 24.0)
        e = self.enc(e, src_key_padding_mask=pad)
        a = self.fuse(e).squeeze(-1).masked_fill(pad, -1e9)
        pooled = (torch.softmax(a, 1).unsqueeze(-1) * e).sum(1)
        demo = self.demo(torch.cat([static, (h / 96.0).unsqueeze(1)], 1))
        return self.head(torch.cat([pooled, demo], 1)).squeeze(-1)
