"""Simulate a jobs file on this machine (the free version of modal_search.py::score_jobs).

    cd <starter kit> && .venv/bin/python /media/skr/storage/kaggle/halo/buildops/local_score_jobs.py \
        --jobs buildops/runs/refine4_jobs.jsonl --out buildops/runs/refine4_scored.jsonl --workers 16

Each input line needs "item" and "plan" (other fields are kept). Resumable: rows already in --out are skipped.
Same output rows as the Modal version, so refine.py pick reads either.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from eval_plans import _init_worker, plan_key  # noqa: E402


def _run(job: dict) -> dict:
    from day_sim import run_day
    try:
        r = run_day(job["config"], job["date"], job["plan"], job.get("overrides") or None)
    except Exception as e:
        return {**job, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    return {**job, **{k: v for k, v in r.items() if k not in ("config", "date", "overrides")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(task.DATA / "items.jsonl")}
    done = set()
    if Path(args.out).exists():
        for line in open(args.out):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["item"], plan_key(r["plan"]), r.get("sample")))
    jobs = []
    for line in open(args.jobs):
        j = json.loads(line)
        if (j["item"], plan_key(j["plan"]), j.get("sample")) in done:
            continue
        it = items[j["item"]]
        jobs.append({**j, "config": it["config"], "date": it["date"], "overrides": it.get("overrides") or {}})
    print(f"{len(jobs)} simulations ({len(done)} already done), {args.workers} workers", flush=True)
    t0, n, errors = time.time(), 0, 0
    with open(args.out, "a") as f, ProcessPoolExecutor(args.workers, initializer=_init_worker,
                                                        initargs=(str(task.KIT),)) as ex:
        futures = [ex.submit(_run, j) for j in jobs]
        for fut in as_completed(futures):
            r = fut.result()
            errors += "error" in r
            f.write(json.dumps(r) + "\n")
            f.flush()
            n += 1
            if n % 500 == 0:
                rate = n / (time.time() - t0)
                print(f"  {n}/{len(jobs)} done, {rate:.2f}/s, {errors} errors, eta {(len(jobs) - n) / rate / 60:.0f} min", flush=True)
    print(f"{n} results, {errors} errors in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
