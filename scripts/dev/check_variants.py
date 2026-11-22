"""Dev: causality of structural variants + speed / memory per variant on a small batch."""
import sys, time
import numpy as np, torch
sys.path.insert(0, 'src')
from hgnn.data import load_cohort
from hgnn.graph import GraphDataset, collate
from hgnn.models.gnn import HeteroTransGNN, ObsGraphNet
c = load_cohort('data/processed/mimic')
knn = np.load('data/processed/mimic/concept_knn.npy')
idx = c.index_of('val')[:64]
for name, kw in [("event_k3", dict(event_k=3)), ("hist_all", dict(hist_all=True)), ("obs", dict(knn=knn))]:
    ds = GraphDataset(c, idx, **kw)
    t = time.time(); items = [ds[k] for k in range(len(ds))]; tb = (time.time() - t) / len(ds) * 1000
    for g, _, _ in items:
        assert np.all(g["hist_src"] < g["hist_dst"])
        if len(g["oo_src"]):
            assert np.all(g["obs_dst"][g["oo_src"]] == g["obs_dst"][g["oo_dst"]])  # same state only
    b = collate(*zip(*items)); b = {k: v.cuda() for k, v in b.items()}
    emb = torch.load('data/processed/mimic/concept_bert.pt')
    m = (ObsGraphNet(c.n_concepts, emb, 128, 4, 2, 2) if name == "obs"
         else HeteroTransGNN(c.n_concepts, emb, hidden=128, layers=2, conv="gat")).cuda()
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    for _ in range(3):
        m(b).sum().backward()
    torch.cuda.synchronize()
    print(f"{name}: build {tb:.1f} ms/graph, obs edges {b['obs_index'].shape[1]}, oo {b['oo_index'].shape[1]}, "
          f"hist {b['hist_index'].shape[1]}, step {(time.time()-t)/3:.2f}s, peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
print("causality checks passed")
