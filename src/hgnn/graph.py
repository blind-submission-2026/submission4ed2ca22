"""Per-patient dynamic heterogeneous graphs (inductive, causal).

For patient i with hourly states h = 1..H (hours after onset, while alive and in the ICU):
  observation edges  concept c -> state h   if c was measured in (h - lookback, h]
      edge attributes: value  = last standardized value in the window
                       recency = (h - time of last value) / lookback
                       density = log(1 + number of values in the window)
                       trend   = last value - previous value (0 if only one value)
                       mean / min / max = window summaries of the standardized values
  history edges      state h - lag -> state h   for lag in LAGS (attribute: lag in hours)
  state features     h / MAX_H, log(1 + obs in window), concepts in window / 50,
                     log(1 + obs since window start), age / 100, sex
Concept nodes carry only a concept index (embedding looked up in the model) and never receive messages,
so every state depends only on data recorded up to its own time.

Structural variants (defaults reproduce the main model):
  event_k   > 1 : one edge for each of the last event_k values of a concept in the window (value, recency and trend
                  of that value; density / mean / min / max of the window)
  hist_all      : history edges from every earlier state instead of the fixed LAGS
  knn           : array [n_concepts, k] of related concepts; adds edges between observation edges of the same state
                  (used by the observation-node model, where each observation edge becomes a node)
"""
import numpy as np
import torch

from .data import LANDMARKS, MAX_H

LAGS = np.array([1, 2, 3, 4, 5, 6, 9, 12, 15, 18, 21, 24, 36, 48, 60, 72, 84, 96])
EDGE_FEATS = ["value", "recency", "density", "trend", "mean", "min", "max"]


def build_graph(cid, t, z, n_states, age, male, lookback=24.0, landmark_elig=None, event_k=1, hist_all=False,
                knn=None):
    hours = np.arange(1, n_states + 1, dtype=np.float32)
    src, dst, attrs = [], [], []
    n_obs = np.zeros(n_states, dtype=np.float32)
    n_con = np.zeros(n_states, dtype=np.float32)
    concepts = np.unique(cid[t <= n_states]) if n_states else np.array([], dtype=np.int64)
    local = []
    for k, c in enumerate(concepts):
        m = cid == c
        tc, zc = t[m], z[m]
        end = np.searchsorted(tc, hours, side="right")
        start = np.searchsorted(tc, hours - lookback, side="right")
        cnt = end - start
        has = cnt > 0
        if not has.any():
            continue
        e = end[has] - 1
        last = zc[e]
        prev = np.where(cnt[has] >= 2, zc[np.maximum(e - 1, 0)], last)
        rec = (hours[has] - tc[e]) / lookback
        st, en = start[has], end[has]
        csum = np.concatenate([[0.0], np.cumsum(zc)])
        mean = (csum[en] - csum[st]) / cnt[has]
        pos = np.arange(len(zc))[:, None]
        inwin = (pos >= st[None, :]) & (pos < en[None, :])          # events x states-with-data
        mn = np.where(inwin, zc[:, None], np.inf).min(axis=0)
        mx = np.where(inwin, zc[:, None], -np.inf).max(axis=0)
        dens = np.log1p(cnt[has])
        for j in range(event_k):
            ej = e - j
            ok = ej >= st
            if not ok.any():
                break
            vj = zc[np.where(ok, ej, 0)]
            pj = np.where(ej - 1 >= st, zc[np.maximum(ej - 1, 0)], vj)
            rj = (hours[has] - tc[np.where(ok, ej, 0)]) / lookback
            src.append(np.full(ok.sum(), len(local)))
            dst.append(np.flatnonzero(has)[ok])
            attrs.append(np.stack([vj, rj, dens, vj - pj, mean, mn, mx], axis=1)[ok])
        n_obs += cnt
        n_con += has
        local.append(c)
    if src:
        src, dst, attrs = np.concatenate(src), np.concatenate(dst), np.concatenate(attrs).astype(np.float32)
    else:
        src = dst = np.zeros(0, dtype=np.int64)
        attrs = np.zeros((0, len(EDGE_FEATS)), dtype=np.float32)
    total = np.searchsorted(t, hours, side="right").astype(np.float32)
    x_state = np.stack([hours / MAX_H, np.log1p(n_obs), n_con / 50.0, np.log1p(total),
                        np.full(n_states, age / 100.0), np.full(n_states, float(male))], axis=1)
    h_src, h_dst, h_lag = [], [], []
    for lag in (np.arange(1, max(n_states, 1)) if hist_all else LAGS):
        d = np.arange(lag, n_states)  # state index h-1 >= lag  <=> h - lag >= 1
        h_src.append(d - lag)
        h_dst.append(d)
        h_lag.append(np.full(len(d), lag, dtype=np.float32))
    eval_l = np.full(n_states, -1, dtype=np.int64)
    if landmark_elig is not None:
        for j, L in enumerate(LANDMARKS):
            if landmark_elig[j] and L <= n_states:
                eval_l[L - 1] = j
    local = np.asarray(local, dtype=np.int64)
    oo_src = oo_dst = np.zeros(0, dtype=np.int64)
    if knn is not None and len(src):
        # observation (concept, state) -> its index; neighbours = related concepts observed at the same state
        n_c = knn.shape[0]
        lookup = -np.ones((n_states, n_c + 1), dtype=np.int64)  # last column: dummy, never observed
        cglob = local[src]
        lookup[dst, cglob] = np.arange(len(src))
        nb = lookup[dst[:, None], np.where(knn[cglob] < 0, n_c, knn[cglob])]
        r, cidx = np.nonzero(nb >= 0)
        oo_src, oo_dst = nb[r, cidx], r
    return {
        "oo_src": oo_src.astype(np.int64), "oo_dst": oo_dst.astype(np.int64),
        "x_state": x_state.astype(np.float32), "concepts": local,
        "obs_src": src.astype(np.int64), "obs_dst": dst.astype(np.int64), "obs_attr": attrs,
        "hist_src": np.concatenate(h_src).astype(np.int64) if h_src else np.zeros(0, dtype=np.int64),
        "hist_dst": np.concatenate(h_dst).astype(np.int64) if h_dst else np.zeros(0, dtype=np.int64),
        "hist_lag": np.concatenate(h_lag) if h_lag else np.zeros(0, dtype=np.float32), "eval_landmark": eval_l,
    }


def collate(graphs, labels, patient_idx):
    """Concatenate per-patient graphs into one disjoint batch graph."""
    xs, cons, os_, od, oa, hs, hd, hl, ys, ev, pid = [], [], [], [], [], [], [], [], [], [], []
    oos, ood = [], []
    s_off = c_off = o_off = 0
    for g, y, p in zip(graphs, labels, patient_idx):
        n = len(g["x_state"])
        xs.append(g["x_state"])
        cons.append(g["concepts"])
        os_.append(g["obs_src"] + c_off)
        od.append(g["obs_dst"] + s_off)
        oa.append(g["obs_attr"])
        hs.append(g["hist_src"] + s_off)
        hd.append(g["hist_dst"] + s_off)
        hl.append(g["hist_lag"])
        ys.append(np.full(n, y, dtype=np.float32))
        ev.append(g["eval_landmark"])
        pid.append(np.full(n, p, dtype=np.int64))
        oos.append(g["oo_src"] + o_off)
        ood.append(g["oo_dst"] + o_off)
        s_off += n
        c_off += len(g["concepts"])
        o_off += len(g["obs_src"])
    cat = lambda a: torch.from_numpy(np.concatenate(a))  # noqa: E731
    return {
        "x_state": cat(xs), "concepts": cat(cons),
        "obs_index": torch.stack([cat(os_), cat(od)]), "obs_attr": cat(oa),
        "hist_index": torch.stack([cat(hs), cat(hd)]), "hist_lag": cat(hl),
        "y": cat(ys), "eval_landmark": cat(ev), "patient": cat(pid),
        "oo_index": torch.stack([cat(oos), cat(ood)]),
    }


class GraphDataset(torch.utils.data.Dataset):
    def __init__(self, cohort, indices, lookback=24.0, event_k=1, hist_all=False, knn=None):
        self.c = cohort
        self.event_k, self.hist_all, self.knn = event_k, hist_all, knn
        self.idx = np.asarray(indices)
        self.lookback = lookback
        p = cohort.patients
        self.n_states = np.array([cohort.n_states(i) for i in self.idx])
        self.age = p["age"].values
        self.male = p["male"].values
        self.y = p["y"].values
        self.elig = p[[f"elig_{L}" for L in LANDMARKS]].values
        keep = self.n_states > 0
        self.idx, self.n_states = self.idx[keep], self.n_states[keep]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        cid, t, z = self.c.events(i)
        g = build_graph(cid, t, z, self.n_states[k], self.age[i], self.male[i], self.lookback, self.elig[i],
                        self.event_k, self.hist_all, self.knn)
        return g, self.y[i], i


def make_loader(dataset, batch_size, shuffle, num_workers=6, seed=0):
    def _collate(items):
        gs, ys, ps = zip(*items)
        return collate(gs, ys, ps)
    # the shuffle order has its own generator (not shared with the worker seeds), so a resumed run that restores
    # loader.sampler.generator continues with exactly the batches the uninterrupted run would have seen
    sampler = torch.utils.data.RandomSampler(dataset, generator=torch.Generator().manual_seed(seed)) if shuffle \
        else None
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=sampler, collate_fn=_collate,
                                       num_workers=num_workers, persistent_workers=num_workers > 0,
                                       generator=torch.Generator().manual_seed(seed + 1))
