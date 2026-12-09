"""Train the STraTS-style triplet Transformer baseline.

  python scripts/train_strats.py --run strats_s0 --seed 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hgnn.data import LANDMARKS, load_cohort  # noqa: E402
from hgnn.strats import EvalSet, STraTS, TrainSet, collate  # noqa: E402


@torch.no_grad()
def predict(model, loader, device, cohort):
    model.eval()
    rows = []
    for cid, t, v, pad, h, st, y, idx, lm in loader:
        logit = model(cid.to(device), t.to(device), v.to(device), pad.to(device), h.to(device), st.to(device))
        rows.append(pd.DataFrame({"idx": idx.numpy(), "landmark": np.array(LANDMARKS)[lm.numpy()],
                                  "prob": torch.sigmoid(logit).cpu().numpy()}))
    df = pd.concat(rows)
    p = cohort.patients
    df["stay_id"] = p["stay_id"].values[df["idx"]]
    df["y"] = p["y"].values[df["idx"]]
    return df.drop(columns="idx")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--data", default=str(ROOT / "data/processed/mimic"))
    a.add_argument("--concept_subset", default=None)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--d", type=int, default=64)
    a.add_argument("--lr", type=float, default=5e-4)
    a.add_argument("--layers", type=int, default=2)
    a.add_argument("--dropout", type=float, default=0.2)
    a.add_argument("--wd", type=float, default=1e-4)
    a.add_argument("--batch", type=int, default=64)
    a.add_argument("--epochs", type=int, default=60)
    a.add_argument("--patience", type=int, default=8)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--eval_data", default=None, help="also predict every patient of this processed cohort")
    a.add_argument("--init_from", default=None, help="run name whose model.pt initialises the weights")
    a.add_argument("--eval_only", action="store_true")
    args = a.parse_args()
    torch.manual_seed(args.seed)
    out = ROOT / "results/runs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    subset = pd.read_csv(args.concept_subset)["concept"].tolist() if args.concept_subset else None
    cohort = load_cohort(args.data, subset)
    dl = lambda ds, sh, bs: torch.utils.data.DataLoader(  # noqa: E731
        ds, batch_size=bs, shuffle=sh, collate_fn=collate, num_workers=args.workers, persistent_workers=True,
        generator=torch.Generator().manual_seed(args.seed))
    dl_tr = dl(TrainSet(cohort, cohort.index_of("train"), args.seed), True, args.batch)
    dl_va = dl(EvalSet(cohort, cohort.index_of("val")), False, args.batch * 2)
    dl_te = dl(EvalSet(cohort, cohort.index_of("test")), False, args.batch * 2)
    device = torch.device("cuda")
    model = STraTS(cohort.n_concepts, args.d, args.layers, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    lossf = torch.nn.BCEWithLogitsLoss()
    if args.init_from:
        model.load_state_dict(torch.load(ROOT / "results/runs" / args.init_from / "model.pt"))
        torch.save(model.state_dict(), out / "model.pt")
    best, bad, log = -1, 0, []
    for ep in range(0 if args.eval_only else args.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for cid, t, v, pad, h, st, y, idx, lm in dl_tr:
            logit = model(cid.to(device), t.to(device), v.to(device), pad.to(device), h.to(device), st.to(device))
            loss = lossf(logit, y.to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        va = predict(model, dl_va, device, cohort)
        auc = float(np.mean([roc_auc_score(g["y"], g["prob"]) for _, g in va.groupby("landmark")]))
        log.append({"epoch": ep, "loss": tot / nb, "val_mean_auroc": auc, "sec": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        if auc > best:
            best, bad = auc, 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(torch.load(out / "model.pt"))
    predict(model, dl_va, device, cohort).to_parquet(out / "pred_val.parquet", index=False)
    predict(model, dl_te, device, cohort).to_parquet(out / "pred_test.parquet", index=False)
    pd.DataFrame(log).to_csv(out / "log.csv", index=False)
    if args.eval_data:
        ext = load_cohort(args.eval_data, subset)
        dl_ext = torch.utils.data.DataLoader(EvalSet(ext, np.arange(len(ext.patients))), batch_size=args.batch * 2,
                                             collate_fn=collate, num_workers=args.workers)
        predict(model, dl_ext, device, ext).to_parquet(out / "pred_ext.parquet", index=False)
    print("best val mean AUROC", best)


if __name__ == "__main__":
    main()
