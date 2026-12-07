"""Run building-day simulations on Modal, one container per run.

Test:  modal run buildops/modal_sim.py --n-random 8
Each run gets its own CPU, so many runs in parallel don't slow each other down the way they do on one machine.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
KIT = Path("/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit")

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
                   ignore=["results", "**/__pycache__", "**/*.pdf", "**/*.png"])
    .add_local_file(HERE / "plan_space.py", "/buildops/plan_space.py")
    .add_local_file(HERE / "plan_policy.py", "/buildops/plan_policy.py")
    .add_local_file(HERE / "day_sim.py", "/buildops/day_sim.py")
    .add_local_file(HERE / "sb_meta.py", "/buildops/sb_meta.py")
)
app = modal.App("halo-buildops-sim", image=image)


@app.function(cpu=1.0, memory=3072, timeout=1800, retries=1)
def run_one(config: str, date: str, plan: dict | None) -> dict:
    import os
    import sys
    os.chdir("/kit")
    sys.path[:0] = ["/kit", "/buildops"]
    from day_sim import run_day
    return run_day(config, date, plan)


@app.local_entrypoint()
def main(n_random: int = 8, config: str = "smart_buildings/training_scenarios/building_train_8/atlanta_1/config.gin",
         date: str = "2023-02-01"):
    import sys
    sys.path.insert(0, str(HERE))
    import random
    import statistics
    from plan_space import DEFAULT_PLAN, random_plan

    rng = random.Random(0)
    tasks = [(config, date, dict(DEFAULT_PLAN))] + [(config, date, random_plan(rng)) for _ in range(n_random)]
    t = time.time()
    results = list(run_one.starmap(tasks))
    wall = time.time() - t
    base = results[0]
    print(f"default plan: cost {base['cost']:.5f} (local run gave 0.11275), {base['seconds']} s inside the container")
    for r in results[1:]:
        print(f"  random: cost {r['cost']:.5f}  {r['seconds']} s")
    print(f"{len(tasks)} runs in parallel: wall {wall:.0f} s; mean {statistics.mean(r['seconds'] for r in results):.1f} s per run")
    out = HERE / "runs" / "modal_test.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in results))
