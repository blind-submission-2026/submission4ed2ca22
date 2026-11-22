"""Send the serialised landmark states (results/llm/prompts.jsonl) to a running StartLux-Decision server.

Start the server first (in the separate 'startlux' environment), for example
  startlux-decide serve --model <model folder> --backend transformers --port 8090             (local, one GPU)
  startlux-decide serve --model <model folder> --launch-vllm --gpus 0 --port 8090              (server, vLLM)
The yes/no answer is the model's probability of "yes" (death before hospital discharge), read in one pass
(think_mode never) unless --think_mode is given. Resumable: requests already answered in the output file are skipped.
Output: results/llm/pred_<tag>.jsonl (id, p_yes, think_mode, model, input_tokens)

  python scripts/llm_run.py --tag startlux27b --url http://localhost:8090 --workers 8
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ask(url, row, think_mode, timeout):
    body = {"state": row["state"], "questions": {"death": row["question"]}, "think_mode": think_mode}
    req = urllib.request.Request(url.rstrip("/") + "/v1/systemone", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ans = json.loads(r.read())
    return {"id": row["id"], "p_yes": ans["answers"]["death"]["noul"], "think_mode": think_mode,
            "model": ans.get("model"), "input_tokens": ans.get("usage", {}).get("input_tokens")}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tag", required=True)
    a.add_argument("--url", default="http://localhost:8090")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--think_mode", default="never", choices=["never", "auto", "always"])
    a.add_argument("--limit", type=int, default=0, help="pilot: first N requests per setting and landmark")
    a.add_argument("--timeout", type=float, default=600)
    args = a.parse_args()
    rows = [json.loads(l) for l in open(ROOT / "results/llm/prompts.jsonl")]
    if args.limit:
        seen, keep = {}, []
        for r in rows:
            k = (r["setting"], r["landmark"])
            seen[k] = seen.get(k, 0) + 1
            if seen[k] <= args.limit:
                keep.append(r)
        rows = keep
    out = ROOT / f"results/llm/pred_{args.tag}.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} requests, {len(done)} already answered, {len(todo)} to send", flush=True)
    t0, n = time.time(), 0
    with open(out, "a") as f, ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(ask, args.url, r, args.think_mode, args.timeout) for r in todo]
        for fu in as_completed(futs):
            try:
                f.write(json.dumps(fu.result()) + "\n")
                f.flush()
                n += 1
            except Exception as e:  # noqa: BLE001  (a failed request is retried on the next run)
                print("request failed:", str(e)[:200], flush=True)
            if n and n % 100 == 0:
                print(f"{n}/{len(todo)} answered, {n / (time.time() - t0):.2f} per second", flush=True)
    print(f"done: {n} answered in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
