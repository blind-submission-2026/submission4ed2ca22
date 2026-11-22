"""Train hourly-grid sequence baselines (GRU-D, LSTM/GRU with LOCF + mask).

  python scripts/train_seq.py --run grud_s0 --model grud --seed 0
  python scripts/train_seq.py --run lstm_s0 --model lstm --seed 0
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
from hgnn.sequence import GRUD, LOCFRNN, SeqDataset  # noqa: E402


@torch.no_grad()
def predict(model, loader, device, cohort):
    model.eval()
    rows = []
    for x, m, d, last, st, y, sup, ev, idx in loader:
        logit = model(x.to(device), m.to(device), d.to(device), last.to(device), st.to(device))
        prob = torch.sigmoid(logit).cpu().numpy()
        ev = ev.numpy()
        b, t = np.nonzero(ev >= 0)
        rows.append(pd.DataFrame({"idx": idx.numpy()[b], "landmark": np.array(LANDMARKS)[ev[b, t]],
                                  "prob": prob[b, t]}))
    df = pd.concat(rows)
    p = cohort.patients
    df["stay_id"] = p["stay_id"].values[df["idx"]]
    df["y"] = p["y"].values[df["idx"]]
    return df.drop(columns="idx")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--model", default="grud", choices=["grud", "lstm", "gru"])
    a.add_argument("--data", default=str(ROOT / "data/processed/mimic"))
    a.add_argument("--concept_subset", default=None)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--hidden", type=int, default=128)
    a.add_argument("--dropout", type=float, default=0.2)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--wd", type=float, default=1e-4)
    a.add_argument("--batch", type=int, default=128)
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--patience", type=int, default=5)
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
    mk = lambda ix, sh, bs: torch.utils.data.DataLoader(  # noqa: E731
        SeqDataset(cohort, ix), batch_size=bs, shuffle=sh, num_workers=args.workers,
        persistent_workers=True, generator=torch.Generator().manual_seed(args.seed))
    dl_tr = mk(cohort.index_of("train"), True, args.batch)
    dl_va = mk(cohort.index_of("val"), False, args.batch * 2)
    dl_te = mk(cohort.index_of("test"), False, args.batch * 2)
    device = torch.device("cuda")
    C = cohort.n_concepts
    model = (GRUD(C, args.hidden, args.dropout) if args.model == "grud"
             else LOCFRNN(C, args.hidden, args.dropout, args.model)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    if args.init_from:
        model.load_state_dict(torch.load(ROOT / "results/runs" / args.init_from / "model.pt"))
        torch.save(model.state_dict(), out / "model.pt")
    best, bad, log = -1, 0, []
    for ep in range(0 if args.eval_only else args.epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x, m, d, last, st, y, sup, ev, idx in dl_tr:
            x, m, d, last, st, sup = (v.to(device) for v in (x, m, d, last, st, sup))
            logit = model(x, m, d, last, st)
            target = y.to(device).unsqueeze(1).expand_as(logit)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit, target, reduction="none")
                    * sup).sum() / sup.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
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
        dl_ext = torch.utils.data.DataLoader(SeqDataset(ext, np.arange(len(ext.patients))), batch_size=args.batch * 2,
                                             num_workers=args.workers)
        predict(model, dl_ext, device, ext).to_parquet(out / "pred_ext.parquet", index=False)
    print("best val mean AUROC", best)


if __name__ == "__main__":
    main()
