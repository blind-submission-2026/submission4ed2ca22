"""HeteroTransGNN v2: relation-aware graph transformer over per-patient causal graphs.

Relations: observation (concept -> state, edge attributes projected and injected into attention and message)
           history     (earlier state -> state, sinusoidal encoding of the time lag)
Each layer: x_state <- LayerNorm(x_state + Dropout(ReLU(sum_r TransformerConv_r(...))))
Concept nodes are initialised from an embedding table (Bio-ClinicalBERT, random, or learned) and are not
updated by patient messages.
"""
import math

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, SAGEConv, TransformerConv

from ..graph import EDGE_FEATS


class TimeEncoder(nn.Module):
    def __init__(self, dim, scale=1.0):
        super().__init__()
        self.register_buffer("div", torch.exp(torch.arange(0, dim, 2) * -(math.log(10000.0) / dim)))
        self.scale = scale
        self.dim = dim

    def forward(self, t):
        t = t.unsqueeze(-1) * self.scale
        pe = torch.zeros(t.shape[0], self.dim, device=t.device)
        pe[:, 0::2] = torch.sin(t * self.div)
        pe[:, 1::2] = torch.cos(t * self.div)
        return pe


class HeteroTransGNN(nn.Module):
    def __init__(self, n_concepts, concept_init=None, init_mode="bert_frozen", hidden=128, heads=4, layers=2,
                 dropout=0.2, edge_feats=EDGE_FEATS, use_history=True, conv="transformer", state_dim=6,
                 time_scale=1.0, jk=False, dropedge=0.0):
        super().__init__()
        self.jk, self.dropedge = jk, dropedge
        self.edge_cols = [EDGE_FEATS.index(f) for f in edge_feats]
        self.use_history = use_history
        if init_mode in ("bert_frozen", "bert_trainable"):
            emb = nn.Embedding.from_pretrained(concept_init, freeze=(init_mode == "bert_frozen"))
        elif init_mode == "random_frozen":
            emb = nn.Embedding.from_pretrained(torch.randn(n_concepts, concept_init.shape[1]), freeze=True)
        elif init_mode == "learned":
            emb = nn.Embedding(n_concepts, hidden)
        elif init_mode == "zero":
            emb = nn.Embedding.from_pretrained(torch.zeros(n_concepts, hidden), freeze=True)
        else:
            raise ValueError(init_mode)
        self.concept_emb = emb
        self.concept_proj = nn.Sequential(nn.Linear(emb.embedding_dim, hidden), nn.LayerNorm(hidden))
        self.state_proj = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                        nn.LayerNorm(hidden))
        self.time_enc = TimeEncoder(hidden, scale=time_scale)
        self.has_edge_attr = len(self.edge_cols) > 0
        self.obs_edge_proj = nn.Linear(len(self.edge_cols), hidden) if self.has_edge_attr else None
        self.obs_convs, self.hist_convs, self.norms = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(layers):
            self.obs_convs.append(self._conv(conv, hidden, heads, dropout, edge=self.has_edge_attr))
            if use_history:
                self.hist_convs.append(self._conv(conv, hidden, heads, dropout, edge=True))
            self.norms.append(nn.LayerNorm(hidden))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.conv_type = conv

    @staticmethod
    def _conv(kind, hidden, heads, dropout, edge):
        ed = hidden if edge else None
        if kind == "transformer":
            return TransformerConv(hidden, hidden // heads, heads=heads, dropout=dropout, edge_dim=ed, beta=True)
        if kind == "gat":
            return GATv2Conv(hidden, hidden // heads, heads=heads, dropout=dropout, edge_dim=ed,
                             add_self_loops=False)
        if kind == "sage":
            return SAGEConv(hidden, hidden)
        raise ValueError(kind)

    def _run_conv(self, conv, x, index, attr):
        if self.conv_type == "sage":
            return conv(x, index)
        return conv(x, index, attr) if attr is not None else conv(x, index)

    def forward(self, b):
        xc = self.concept_proj(self.concept_emb(b["concepts"]))
        xs = self.state_proj(b["x_state"])
        oa = self.obs_edge_proj(b["obs_attr"][:, self.edge_cols]) if self.has_edge_attr else None
        ha = self.time_enc(b["hist_lag"]) if self.use_history else None
        n_c = xc.shape[0]
        # bipartite concept->state: stack nodes so a homogeneous conv can be used with shifted indices
        obs_index = torch.stack([b["obs_index"][0], b["obs_index"][1] + n_c])
        hist_index = b["hist_index"]
        if self.training and self.dropedge > 0:
            ko = torch.rand(obs_index.shape[1], device=xs.device) >= self.dropedge
            obs_index, oa = obs_index[:, ko], (oa[ko] if oa is not None else None)
            kh = torch.rand(hist_index.shape[1], device=xs.device) >= self.dropedge
            hist_index, ha = hist_index[:, kh], (ha[kh] if ha is not None else None)
        outs = []
        for k in range(len(self.obs_convs)):
            x_all = torch.cat([xc, xs], dim=0)
            m = self._run_conv(self.obs_convs[k], x_all, obs_index, oa)[n_c:]
            if self.use_history:
                m = m + self._run_conv(self.hist_convs[k], xs, hist_index, ha)
            xs = self.norms[k](xs + self.dropout(torch.relu(m)))
            outs.append(xs)
        if self.jk:
            xs = torch.stack(outs, 0).max(0).values
        return self.head(xs).squeeze(-1)


class ObsGraphNet(nn.Module):
    """Observation-node variant: each (state, concept) observation is a node.

    Observation node = concept embedding + projected edge attributes. Observations of the same state exchange
    messages along a concept relation graph (variable interactions), are aggregated into the state by attention,
    and states exchange messages along history edges. All edges stay within a state or point forward in time.
    """

    def __init__(self, n_concepts, concept_init=None, hidden=128, heads=4, var_layers=2, layers=2, dropout=0.2,
                 edge_dim=4, state_dim=6, jk=False, dropedge=0.0):
        super().__init__()
        self.jk, self.dropedge = jk, dropedge
        self.edge_cols = list(range(edge_dim))
        if concept_init is not None:
            self.concept_emb = nn.Embedding.from_pretrained(concept_init, freeze=True)
        else:
            self.concept_emb = nn.Embedding(n_concepts, hidden)
        self.concept_proj = nn.Linear(self.concept_emb.embedding_dim, hidden)
        self.attr_proj = nn.Linear(edge_dim, hidden)
        self.obs_norm = nn.LayerNorm(hidden)
        self.state_proj = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                        nn.LayerNorm(hidden))
        self.time_enc = TimeEncoder(hidden)
        self.var_convs = nn.ModuleList([GATv2Conv(hidden, hidden // heads, heads=heads, dropout=dropout,
                                                  add_self_loops=True) for _ in range(var_layers)])
        self.var_norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(var_layers)])
        self.agg_convs = nn.ModuleList([GATv2Conv(hidden, hidden // heads, heads=heads, dropout=dropout,
                                                  add_self_loops=False) for _ in range(layers)])
        self.hist_convs = nn.ModuleList([GATv2Conv(hidden, hidden // heads, heads=heads, dropout=dropout,
                                                   edge_dim=hidden, add_self_loops=False) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, b):
        cg = b["concepts"][b["obs_index"][0]]
        xo = self.obs_norm(torch.relu(self.concept_proj(self.concept_emb(cg))
                                      + self.attr_proj(b["obs_attr"][:, self.edge_cols])))
        oo, hist_index, ha = b["oo_index"], b["hist_index"], self.time_enc(b["hist_lag"])
        if self.training and self.dropedge > 0:
            oo = oo[:, torch.rand(oo.shape[1], device=xo.device) >= self.dropedge]
            kh = torch.rand(hist_index.shape[1], device=xo.device) >= self.dropedge
            hist_index, ha = hist_index[:, kh], ha[kh]
        for conv, norm in zip(self.var_convs, self.var_norms):
            xo = norm(xo + self.dropout(torch.relu(conv(xo, oo))))
        xs = self.state_proj(b["x_state"])
        n_o = xo.shape[0]
        agg_index = torch.stack([torch.arange(n_o, device=xo.device), b["obs_index"][1] + n_o])
        outs = []
        for k in range(len(self.agg_convs)):
            m = self.agg_convs[k](torch.cat([xo, xs], 0), agg_index)[n_o:]
            m = m + self.hist_convs[k](xs, hist_index, ha)
            xs = self.norms[k](xs + self.dropout(torch.relu(m)))
            outs.append(xs)
        if self.jk:
            xs = torch.stack(outs, 0).max(0).values
        return self.head(xs).squeeze(-1)
