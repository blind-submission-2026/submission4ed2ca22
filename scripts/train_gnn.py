"""Train / evaluate HeteroTransGNN v2 on a processed cohort.

Every hourly state is supervised with the in-hospital mortality label; model selection uses the mean
validation AUROC over the landmarks. Predictions at landmark states are written for val and test.

Example:
  python scripts/train_gnn.py --run gnn_main_s0 --seed 0
  python scripts/train_gnn.py --run abl_random --init_mode random_frozen --seed 0
"""
import argparse
import contextlib
import json
import os
import random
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
from hgnn.graph import EDGE_FEATS, GraphDataset, make_loader  # noqa: E402
from hgnn.models.gnn import HeteroTransGNN, ObsGraphNet  # noqa: E402


def parser():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--data", default=str(ROOT / "data/processed/mimic"))
    a.add_argument("--concept_subset", default=None, help="csv with a 'concept' column (transport feature set)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--hidden", type=int, default=128)
    a.add_argument("--heads", type=int, default=4)
    a.add_argument("--layers", type=int, default=2)
    a.add_argument("--dropout", type=float, default=0.2)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--wd", type=float, default=1e-4)
    a.add_argument("--batch", type=int, default=64)
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--patience", type=int, default=5)
    a.add_argument("--lookback", type=float, default=24.0)
    a.add_argument("--init_mode", default="bert_frozen",
                   choices=["bert_frozen", "bert_trainable", "random_frozen", "learned", "zero"])
    a.add_argument("--edge_feats", default="value,recency,density,trend")
    a.add_argument("--no_history", action="store_true")
    a.add_argument("--conv", default="transformer", choices=["transformer", "gat", "sage"])
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--max_train", type=int, default=0, help="debug: limit training patients")
    a.add_argument("--eval_data", default=None, help="also predict every patient of this processed cohort")
    a.add_argument("--init_from", default=None, help="run name whose model.pt initialises the weights")
    a.add_argument("--eval_only", action="store_true", help="skip training (use with --init_from)")
    # structural variants
    a.add_argument("--model", default="hetero", choices=["hetero", "obs"],
                   help="obs = observation-node graph with variable-interaction edges")
    a.add_argument("--event_k", type=int, default=1, help="edges for the last k values of each concept")
    a.add_argument("--hist_all", action="store_true", help="history edges from every earlier state")
    a.add_argument("--var_layers", type=int, default=2, help="variable-interaction layers (obs model)")
    a.add_argument("--jk", action="store_true", help="jumping knowledge (max over layers)")
    a.add_argument("--dropedge", type=float, default=0.0)
    a.add_argument("--lm_weight", type=float, default=1.0,
                   help="loss weight of non-landmark states (landmark states have weight 1)")
    a.add_argument("--knn_file", default="concept_knn.npy", help="relation graph file in data/processed/mimic")
    a.add_argument("--no_test", action="store_true", help="skip test predictions (hyperparameter search)")
    a.add_argument("--restart", action="store_true", help="ignore an existing checkpoint or completed run")
    a.add_argument("--precision", default="fp32", choices=["fp32", "tf32", "bf16"],
                   help="tf32: TF32 matrix products; bf16: bfloat16 autocast for the forward pass (implies tf32)")
    return a


def parse():
    return parser().parse_args()


def autocast(precision):
    if precision == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def predict(model, loader, device, cohort, precision="fp32"):
    model.eval()
    rows = []
    for b in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        with autocast(precision):
            logit = model(b).float()
        m = b["eval_landmark"] >= 0
        rows.append(np.stack([b["patient"][m].cpu().numpy(), b["eval_landmark"][m].cpu().numpy(),
                              torch.sigmoid(logit[m]).float().cpu().numpy()], axis=1))
    r = np.concatenate(rows)
    df = pd.DataFrame({"idx": r[:, 0].astype(int), "landmark": np.array(LANDMARKS)[r[:, 1].astype(int)],
                       "prob": r[:, 2]})
    p = cohort.patients
    df["stay_id"] = p["stay_id"].values[df["idx"]]
    df["y"] = p["y"].values[df["idx"]]
    return df.drop(columns="idx")


def mean_auc(df):
    return float(np.mean([roc_auc_score(g["y"], g["prob"]) for _, g in df.groupby("landmark")]))


def main():
    run(parse())


# arguments that may differ between an interrupted run and its continuation
RUNTIME_ARGS = {"workers", "restart", "no_test", "eval_data"}


def save_checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a crash during saving never leaves a broken checkpoint


def check_args(saved, args, out):
    old = {k: v for k, v in saved.items() if k not in RUNTIME_ARGS}
    new = {k: v for k, v in vars(args).items() if k not in RUNTIME_ARGS}
    if old != new:
        diff = {k: (old.get(k), new.get(k)) for k in set(old) | set(new) if old.get(k) != new.get(k)}
        raise ValueError(f"{out} was run with different arguments (saved, now): {diff}; use --restart or a new --run")


def run(args, report=None):
    """Train and evaluate. `report(epoch, val_auroc)` is called after every epoch (used for pruning).

    Resumable: a checkpoint (model, optimizer, scheduler, early-stopping state, log and all random-number states)
    is written after every epoch and the run continues from it when started again with the same arguments.
    A completed run writes DONE and is skipped when started again (use --restart to train from scratch).
    """
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = ROOT / "results/runs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    done, ckpt_path = out / "DONE", out / "ckpt.pt"
    if args.restart:
        done.unlink(missing_ok=True)
        ckpt_path.unlink(missing_ok=True)
    if done.exists():
        info = json.loads(done.read_text())
        check_args(info["args"], args, out)
        print(f"{args.run} already completed (best val mean AUROC {info['best_val_mean_auroc']}); skipping", flush=True)
        return info["best_val_mean_auroc"]
    ckpt = torch.load(ckpt_path, weights_only=False) if ckpt_path.exists() else None
    if ckpt is not None:
        check_args(ckpt["args"], args, out)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    subset = pd.read_csv(args.concept_subset)["concept"].tolist() if args.concept_subset else None
    cohort = load_cohort(args.data, subset)
    emb = torch.load(Path(args.data) / "concept_bert.pt") if args.init_mode.startswith("bert") or \
        args.init_mode == "random_frozen" else None
    if emb is not None and subset is not None:
        full = pd.read_csv(Path(args.data) / "concepts.csv")
        emb = emb[full.set_index("concept").loc[cohort.concepts["concept"], "cid"].values]

    tr_idx = cohort.index_of("train")
    if args.max_train:
        tr_idx = tr_idx[:args.max_train]
    knn = None
    if args.model == "obs":
        knn = np.load(ROOT / "data/processed/mimic" / args.knn_file)
        if subset is not None:  # re-index the relation graph to the concept subset
            full = pd.read_csv(ROOT / "data/processed/mimic/concepts.csv")
            new = -np.ones(len(full), dtype=np.int64)
            keep = full.set_index("concept").loc[cohort.concepts["concept"], "cid"].values
            new[keep] = np.arange(len(keep))
            knn = np.where(knn >= 0, new[np.maximum(knn, 0)], -1)[keep]
    gkw = dict(lookback=args.lookback, event_k=args.event_k, hist_all=args.hist_all, knn=knn)
    ds_tr = GraphDataset(cohort, tr_idx, **gkw)
    ds_va = GraphDataset(cohort, cohort.index_of("val"), **gkw)
    ds_te = GraphDataset(cohort, cohort.index_of("test"), **gkw)
    dl_tr = make_loader(ds_tr, args.batch, True, args.workers, args.seed)
    dl_va = make_loader(ds_va, args.batch, False, args.workers)
    dl_te = make_loader(ds_te, args.batch, False, args.workers)

    device = torch.device("cuda")
    frac = float(os.environ.get("HGNN_GPU_MEM_FRACTION") or 0)
    if frac:  # several trials share one GPU: a trial that needs more memory fails alone, not its neighbours
        torch.cuda.set_per_process_memory_fraction(frac)
    if args.precision in ("tf32", "bf16"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if args.model == "obs":
        model = ObsGraphNet(cohort.n_concepts, emb, args.hidden, args.heads, args.var_layers, args.layers,
                            args.dropout, jk=args.jk, dropedge=args.dropedge).to(device)
    else:
        model = HeteroTransGNN(cohort.n_concepts, emb, args.init_mode, args.hidden, args.heads, args.layers,
                               args.dropout, args.edge_feats.split(",") if args.edge_feats else [],
                               not args.no_history, args.conv, jk=args.jk, dropedge=args.dropedge).to(device)
    if args.init_from and ckpt is None:
        model.load_state_dict(torch.load(ROOT / "results/runs" / args.init_from / "model.pt"))
        torch.save(model.state_dict(), out / "model.pt")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
    best, bad, log, start = -1, 0, [], 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        best, bad, log, start = ckpt["best"], ckpt["bad"], ckpt["log"], ckpt["epoch"]
        torch.set_rng_state(ckpt["rng_torch"])
        if len(ckpt["rng_cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        np.random.set_state(ckpt["rng_numpy"])
        random.setstate(ckpt["rng_python"])
        dl_tr.sampler.generator.set_state(ckpt["rng_loader"])
        print(f"resuming {args.run} at epoch {start} (best so far {best:.4f})", flush=True)
        if report is not None:  # let the pruner see the history of the interrupted run
            for r in log:
                report(r["epoch"], r["val_mean_auroc"])
    stopped = bad >= args.patience
    for ep in range(start, 0 if (args.eval_only or stopped) else args.epochs):
        model.train()
        t0, tot, nb, n_oom = time.time(), 0.0, 0, 0
        torch.cuda.reset_peak_memory_stats()
        for b in dl_tr:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            try:
                w = torch.where(b["eval_landmark"] >= 0, 1.0, args.lm_weight)
                with autocast(args.precision):
                    logit = model(b).float()
                loss = (lossf(logit, b["y"]) * w).sum() / w.sum()
                opt.zero_grad()
                loss.backward()
            except torch.OutOfMemoryError:
                # a rare batch of very long stays: skip it; give up if this is not rare (more than 1% of batches)
                n_oom += 1
                b = w = logit = loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if n_oom > max(3, len(dl_tr) // 100):
                    raise
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        t1 = time.time()
        va = predict(model, dl_va, device, cohort, args.precision)
        auc = mean_auc(va)
        log.append({"epoch": ep, "loss": tot / nb, "val_mean_auroc": auc, "sec": time.time() - t0, "oom_skipped": n_oom,
                    "val_sec": time.time() - t1, "gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
                    "gpu_reserved_gb": torch.cuda.max_memory_reserved() / 1e9})
        print(json.dumps(log[-1]), flush=True)
        if report is not None:
            report(ep, auc)
        if auc > best:
            best, bad = auc, 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            bad += 1
        save_checkpoint(ckpt_path, {
            "epoch": ep + 1, "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
            "best": best, "bad": bad, "log": log, "args": vars(args),
            "rng_torch": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all(),
            "rng_numpy": np.random.get_state(), "rng_python": random.getstate(),
            "rng_loader": dl_tr.sampler.generator.get_state()})
        if bad >= args.patience:
            break
    model.load_state_dict(torch.load(out / "model.pt"))
    predict(model, dl_va, device, cohort, args.precision).to_parquet(out / "pred_val.parquet", index=False)
    if not args.no_test:
        predict(model, dl_te, device, cohort, args.precision).to_parquet(out / "pred_test.parquet", index=False)
    pd.DataFrame(log).to_csv(out / "log.csv", index=False)
    if args.eval_data:
        ext = load_cohort(args.eval_data, subset)
        dl_ext = make_loader(GraphDataset(ext, np.arange(len(ext.patients)), **gkw), args.batch, False,
                             args.workers)
        predict(model, dl_ext, device, ext, args.precision).to_parquet(out / "pred_ext.parquet", index=False)
    done.write_text(json.dumps({"best_val_mean_auroc": best, "args": vars(args)}, indent=2))
    ckpt_path.unlink(missing_ok=True)
    print("best val mean AUROC", best)
    return best


if __name__ == "__main__":
    main()
