"""Teacher search on Modal: 32 plans per item, in two rounds, one container per simulated day.

Round 1 (16 plans): the default plan, two rule-based plans that line the schedule up with the occupants, and
13 random plans. Round 2 (16 plans): random variations around the best three of round 1.
Every result is appended to runs/search.jsonl as it arrives, and a rerun skips what is already there, so the
search can be stopped and resumed.

    cd /media/skr/storage/kaggle/halo && modal run buildops/modal_search.py --splits dev --limit-items 4 --rounds 1
    cd /media/skr/storage/kaggle/halo && modal run buildops/modal_search.py --splits train dev test fresh

The local half uses only the standard library and plan_space, because Modal's CLI environment has no numpy.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
KIT = Path("/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit")
DATA = Path("/media/skr/storage/kaggle/halo/scratch/buildops_data")
OUT = HERE / "runs" / "search.jsonl"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy==2.0.2", "numba==0.60.0", "pandas==2.3.3", "matplotlib==3.10.0", "gymnasium==1.2.0",
        "gin-config==0.5.0", "opencv-python-headless==4.13.0.92", "protobuf==5.29.5", "pillow==11.3.0",
        "pytz==2025.2", "holidays==0.95", "plotly==5.24.1", "seaborn==0.13.2", "scipy==1.16.3",
        "scikit-learn==1.6.1", "pyyaml==6.0.3", "absl-py==1.4.0", "importlib_resources==7.1.0",
        "imageio==2.37.3", "tqdm==4.67.3",
    )
    .add_local_dir(KIT / "smart_buildings", "/kit/smart_buildings",
                   ignore=["results", "training_scenarios", "**/__pycache__", "**/*.pdf", "**/*.png"])
    .add_local_dir(DATA / "scenarios", str(DATA / "scenarios"), ignore=["**/metrics", "**/metrics/**"])
    .add_local_file(HERE / "plan_space.py", "/buildops/plan_space.py")
    .add_local_file(HERE / "plan_policy.py", "/buildops/plan_policy.py")
    .add_local_file(HERE / "day_sim.py", "/buildops/day_sim.py")
    .add_local_file(HERE / "sb_meta.py", "/buildops/sb_meta.py")
)
app = modal.App("halo-buildops-search", image=image)


@app.function(cpu=1.0, memory=2048, timeout=1200, retries=1, max_containers=200)
def run_job(job: dict) -> dict:
    import os
    os.chdir("/kit")
    sys.path[:0] = ["/kit", "/buildops"]
    from day_sim import run_day
    try:
        result = run_day(job["config"], job["date"], job["plan"], job.get("overrides") or None)
    except Exception as e:  # keep going; the row records the failure
        return {**job, "error": f"{type(e).__name__}: {str(e)[:300]}"}
    return {**job, **{k: v for k, v in result.items() if k not in ("config", "date", "overrides")}}


sys.path.insert(0, str(HERE))
try:
    from search_plans import plan_key, round1_plans, round2_plans  # noqa: E402
except ImportError:  # inside a Modal container, where only run_job runs and search_plans.py is absent
    pass


@app.local_entrypoint()
def main(splits: str = "dev", limit_items: int = 0, rounds: int = 2, kind: str = "all", out: str = "",
         only_new: bool = False, batch: str = ""):
    """only_new: skip items that already have results in any other runs/search*.jsonl file."""
    global OUT
    sys.path.insert(0, str(HERE))
    items = [json.loads(l) for l in open(DATA / "items.jsonl")]
    items = [it for it in items if it["split"] in splits.split()]
    if batch:
        items = [it for it in items if it.get("batch") == batch]
    if only_new:
        target = (HERE / "runs" / out) if out else OUT
        old_ids = set()
        for path in (HERE / "runs").glob("search*.jsonl"):
            if path.resolve() != target.resolve():
                old_ids |= {json.loads(l)["item"] for l in open(path)}
        items = [it for it in items if it["id"] not in old_ids]
        print(f"only_new: {len(items)} items without earlier results", flush=True)
    if kind != "all":
        items = [it for it in items if ("note" in it) == (kind == "notes")]
    if out:
        OUT = HERE / "runs" / out
    if limit_items:
        items = items[:limit_items]
    by_id = {it["id"]: it for it in items}
    OUT.parent.mkdir(exist_ok=True)
    done: dict[str, list[dict]] = {i: [] for i in by_id}
    if OUT.exists():
        for line in open(OUT):
            r = json.loads(line)
            if r["item"] in done and "error" not in r:
                done[r["item"]].append(r)

    def run(jobs: list[dict], label: str) -> None:
        if not jobs:
            print(f"{label}: nothing to do", flush=True)
            return
        t0, n, errors = time.time(), 0, 0
        print(f"{label}: {len(jobs)} simulations", flush=True)
        with open(OUT, "a") as out:
            for r in run_job.map(jobs, order_outputs=False, return_exceptions=True):
                if isinstance(r, Exception):
                    errors += 1
                    continue
                out.write(json.dumps(r) + "\n")
                out.flush()
                if "error" in r:
                    errors += 1
                else:
                    done[r["item"]].append(r)
                n += 1
                if n % 500 == 0:
                    rate = n / (time.time() - t0)
                    print(f"  {n}/{len(jobs)} done, {rate:.1f}/s, {errors} errors, eta {(len(jobs) - n) / rate / 60:.0f} min", flush=True)
        print(f"{label}: {n} results, {errors} errors, {(time.time() - t0) / 60:.1f} min", flush=True)

    def job(item: dict, plan: dict, rnd: int) -> dict:
        return {"item": item["id"], "config": item["config"], "date": item["date"], "plan": plan, "round": rnd,
                "overrides": item.get("overrides") or {}}

    jobs = []
    for it in items:
        seen = {plan_key(r["plan"]) for r in done[it["id"]]}
        jobs += [job(it, p, 1) for p in round1_plans(it) if plan_key(p) not in seen]
    run(jobs, "round 1")
    if rounds >= 2:
        jobs = []
        for it in items:
            if sum(r["round"] == 2 for r in done[it["id"]]) == 0:
                jobs += [job(it, p, 2) for p in round2_plans(it, done[it["id"]])]
        run(jobs, "round 2")


@app.local_entrypoint()
def score_jobs(jobs_file: str, out: str):
    """Simulate arbitrary (item, plan) jobs, e.g. plans sampled from a model:
        modal run buildops/modal_search.py::score_jobs --jobs-file runs/samples_v1.jsonl --out samples_v1_scored.jsonl
    Each input line needs "item" and "plan" (other fields are kept). Resumable: rows already in `out` are skipped."""
    items = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "items.jsonl")}
    out_path = HERE / "runs" / out
    done = set()
    if out_path.exists():
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["item"], plan_key(r["plan"]), r.get("sample")))
    jobs = []
    for line in open(HERE / jobs_file if not jobs_file.startswith("/") else jobs_file):
        j = json.loads(line)
        it = items[j["item"]]
        if (j["item"], plan_key(j["plan"]), j.get("sample")) in done:
            continue
        jobs.append({**j, "config": it["config"], "date": it["date"], "overrides": it.get("overrides") or {}})
    print(f"{len(jobs)} simulations ({len(done)} already done)", flush=True)
    t0, n = time.time(), 0
    with open(out_path, "a") as f:
        for r in run_job.map(jobs, order_outputs=False, return_exceptions=True):
            if isinstance(r, Exception):
                continue
            f.write(json.dumps(r) + "\n")
            f.flush()
            n += 1
            if n % 500 == 0:
                print(f"  {n}/{len(jobs)} done, {n / (time.time() - t0):.1f}/s", flush=True)
    print(f"{n} results in {(time.time() - t0) / 60:.1f} min", flush=True)
