"""Sample several plans per item from a served model, for the self-improvement round.

    cd <starter kit> && .venv/bin/python /media/skr/storage/kaggle/halo/buildops/sample_policy.py \
        --model v2-s405 --split train --n 8 --out buildops/runs/samples_v2.jsonl
Then simulate them:  modal run buildops/modal_search.py::score_jobs --jobs-file runs/samples_v2.jsonl --out samples_v2_scored.jsonl
Each output row: {"item", "sample", "plan", "reply"}. Invalid replies are kept with plan null (they score as invalid).
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from eval_plans import ask  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://localhost:8011/v1")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = [json.loads(l) for l in open(task.DATA / "items.jsonl")]
    items = [it for it in items if it["split"] == args.split]
    jobs = [(it, s) for it in items for s in range(args.n)]

    def one(job):
        it, s = job
        r = ask(args.base_url, args.model, it, 9_000_000 + s * 10_007 + zlib.crc32(it["id"].encode()) % 10_000, args.temperature, 1.0, 512, False)
        plan, info = task.parse_plan(r.get("content"))
        return {"item": it["id"], "sample": s, "plan": plan, "valid": info["valid"], "reply": r.get("content")}

    with ThreadPoolExecutor(64) as ex:
        rows = list(ex.map(one, jobs))
    with open(args.out, "w") as f:
        for r in rows:
            if r["plan"] is not None:
                f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} samples, {sum(r['plan'] is not None for r in rows)} valid -> {args.out}")


if __name__ == "__main__":
    main()
