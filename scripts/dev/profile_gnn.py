"""Dev: GNN speed / peak GPU memory by batch size."""
import sys, time, torch
sys.path.insert(0, 'src')
from hgnn.data import load_cohort
from hgnn.graph import GraphDataset, make_loader
from hgnn.models.gnn import HeteroTransGNN
c = load_cohort('data/processed/mimic')
ds = GraphDataset(c, c.index_of('val')[:1024])
m = HeteroTransGNN(c.n_concepts, torch.load('data/processed/mimic/concept_bert.pt')).cuda()
for bs, train in [(32, True), (64, True), (32, False), (64, False), (128, False)]:
    m.train(train); torch.cuda.reset_peak_memory_stats()
    dl = make_loader(ds, bs, False, 4)
    torch.cuda.synchronize(); t = time.time()
    with torch.set_grad_enabled(train):
        for b in dl:
            b = {k: v.cuda() for k, v in b.items()}; o = m(b)
            if train: o.sum().backward()
    torch.cuda.synchronize()
    print('bs', bs, 'train' if train else 'eval', 'sec', round(time.time() - t, 1),
          'peakGB', round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
