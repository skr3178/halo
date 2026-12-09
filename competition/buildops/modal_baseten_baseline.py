"""Large-model baselines on Baseten Model APIs (9 Dec 2026): NVIDIA's big Nemotrons, prompted with the exact prompt our
model gets, on the same test days. Baseten serves the model; this Modal CPU container runs judge_eval.py against
Baseten's OpenAI-compatible endpoint and simulates every plan in the Smart Buildings simulator, as for our model.

    BASETEN_API_KEY=... modal run buildops/modal_baseten_baseline.py --jobs '<json list of jobs>'

A job: {"name", "model" (Baseten model id), "limit" (0 = all), "thinking", "temperature", "top_p", "max_tokens",
"concurrency"}. Results: /mnt/halo/baseten/<name>/ on the volume and buildops/runs/baseten/<name>/ here.
"""
import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
THIRD_PARTY = HERE / "third_party"
if not THIRD_PARTY.exists():  # our working copy keeps third_party only in the repo
    THIRD_PARTY = HERE.parent / "HALO_competition" / "competition" / "buildops" / "third_party"
BASE_URL = "https://inference.baseten.co/v1"

app = modal.App("buildops-baseten-baseline")
volume = modal.Volume.from_name("buildops-halo", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python",
                  'python3 -m pip install --break-system-packages "modal==1.7.0"')
    .add_local_dir(str(HERE), "/work/buildops",
                   ignore=[f"{d}/**" for d in ("runs", "results", "eval_data_prereg", "demo",
                                                 "third_party", "**/__pycache__")] + ["runs", "results", "demo"])
    .add_local_dir(str(THIRD_PARTY), "/work/buildops/third_party")
)


@app.function(image=image, cpu=16, memory=32768, volumes={"/mnt/halo": volume}, timeout=120 * 60,
              secrets=[modal.Secret.from_dict({"EVAL_API_KEY": os.environ.get("BASETEN_API_KEY", "")})])
def run(job: dict) -> dict:
    import subprocess
    import time
    out = f"/mnt/halo/baseten/{job['name']}"
    cmd = ["python3", "/work/buildops/judge_eval.py", "--base_url", BASE_URL, "--model", job["model"],
           "--seed", "0", "--out", out, "--temperature", str(job.get("temperature", 0.6)),
           "--top_p", str(job.get("top_p", 0.95)), "--max_tokens", str(job.get("max_tokens", 16384)),
           "--concurrency", str(job.get("concurrency", 8)), "--sim_workers", "14"]
    if job.get("limit"):
        cmd += ["--limit", str(job["limit"])]
    if job.get("thinking", True):
        cmd.append("--thinking")
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    res = {"name": job["name"], "rc": r.returncode, "wall_s": round(time.time() - t0),
           "tail": (r.stdout + r.stderr)[-3000:]}
    for f in ("summary.json", "rows.jsonl"):
        p = Path(out, f)
        if p.exists():
            res[f] = p.read_text()
    Path(out, "job.json").write_text(json.dumps({**job, "rc": res["rc"], "wall_s": res["wall_s"]}))
    volume.commit()
    return res


@app.local_entrypoint()
def main(jobs: str):
    assert os.environ.get("BASETEN_API_KEY"), "set BASETEN_API_KEY"
    for res in run.map(json.loads(jobs)):
        keep = HERE / "runs" / "baseten" / res["name"]
        keep.mkdir(parents=True, exist_ok=True)
        for f in ("summary.json", "rows.jsonl"):
            if f in res:
                (keep / f).write_text(res[f])
        print(f"== {res['name']} rc {res['rc']} wall {res['wall_s']} s")
        if "summary.json" in res:
            s = json.loads(res["summary.json"])
            keys = ("n", "valid", "savings", "mean_savings", "unsafe", "unsafe_rate", "generation_s", "simulation_s")
            print({k: s[k] for k in keys if k in s})
        else:
            print(res["tail"][-1500:])
