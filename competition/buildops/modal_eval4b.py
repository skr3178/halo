"""Nano 4B evals on Modal (8 Dec 2026; the user: nothing runs locally until the submission). One container per model:
vLLM with our eval_command launch line + judge_eval.py (and optionally general_check.py) against it, simulator on the
container's CPUs. Models run in parallel. Results: buildops/runs/eval/m_<name>_<data>_<run>_s<seed>/ locally, and
/eval4b/ in the buildops-halo volume as each run finishes (a timeout keeps finished work).

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run buildops/modal_eval4b.py --spec buildops/runs/eval4b_<x>.json

Spec: a JSON list of jobs, each
    {"name": "smpo2m", "model": "/mnt/halo/checkpoints/buildops-smpo2-merged", "adapter": null,
     "evals": [{"data": "dev", "run": "greedy", "seeds": [0]}], "general": false}
data: dev (115), test (eval_data: test + old fresh, 193), dev_nonote (dev with every operator note removed from the
prompt; scoring unchanged, for the notes ablation), fresh / shift (PRE-REGISTERED: only with --allow-prereg, only for
the final model and the base). run: greedy (T=0, one request at a time: repeatable) or t06 (judge_eval's default).
Template: competitions-42's modal_probe_zero_shot.py (image fixes: python symlink, modal client in the image).
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

HALO = "/media/skr/storage/kaggle/halo"
REPO = f"{HALO}/HALO_competition/competition/buildops"
GEN = f"{HALO}/scratch/general_eval"
GPU = os.environ.get("EVAL_GPU", "L40S")
DATA_LOCAL = {"dev": f"{HALO}/scratch/judge_checkout/eval_data_dev", "test": f"{HALO}/buildops/eval_data",
              "fresh": f"{HALO}/buildops/eval_data_prereg/fresh", "shift": f"{HALO}/buildops/eval_data_prereg/shift"}

app = modal.App("buildops-eval4b")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python",
                  'python3 -m pip install --break-system-packages "modal==1.7.0"')
    .env({"HF_HOME": "/mnt/halo/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_dir(f"{HALO}/buildops", "/work/buildops",
                   ignore=["runs", "runs/**", "eval_data_prereg", "eval_data_prereg/**", "**/__pycache__/**"])
    .add_local_dir(f"{REPO}/third_party", "/work/buildops/third_party")
    .add_local_dir(DATA_LOCAL["dev"], "/work/data/dev")
    .add_local_dir(GEN, GEN)
)
PREREG_IMAGE = (image.add_local_dir(DATA_LOCAL["fresh"], "/work/data/fresh")
                .add_local_dir(DATA_LOCAL["shift"], "/work/data/shift"))
volume = modal.Volume.from_name("buildops-halo", version=2)
RUNS = {"greedy": ["--temperature", "0", "--top_p", "1", "--concurrency", "1"], "t06": ["--concurrency", "16"]}


def _data_dir(name: str) -> str:
    if name == "test":
        return "/work/buildops/eval_data"
    if name == "dev_nonote":
        d = Path("/tmp/data_dev_nonote")
        if not d.exists():
            subprocess.run(["cp", "-r", "/work/data/dev", str(d)], check=True)
            rows = [json.loads(l) for l in open(d / "items.jsonl")]
            with open(d / "items.jsonl", "w") as f:
                for r in rows:
                    r.pop("note", None)
                    f.write(json.dumps(r) + "\n")
        return str(d)
    return f"/work/data/{name}"


def _run(job: dict) -> dict:
    sys.path.insert(0, "/work/buildops")
    import eval_command
    served = "buildops" if job.get("adapter") else job["name"]
    cmd = eval_command.launch_args(job["model"], 8000, job.get("adapter"))
    if not job.get("adapter"):
        cmd += ["--served-model-name", job["name"]]
    t0 = time.time()
    server = subprocess.Popen(cmd, stdout=open("/tmp/vllm.log", "w"), stderr=subprocess.STDOUT)
    res: dict = {"name": job["name"], "launch": cmd, "gpu": GPU, "runs": {}}
    while True:
        if server.poll() is not None:
            res["error"] = f"vLLM exited with {server.returncode}"
            res["vllm_tail"] = Path("/tmp/vllm.log").read_text()[-4000:]
            return res
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5); break
        except Exception:
            if time.time() - t0 > 1200:
                res["error"] = "vLLM not ready after 1200 s"; server.kill(); return res
            time.sleep(10)
    res["ready_s"] = round(time.time() - t0)
    keep_root = Path("/mnt/halo/eval4b") / job["name"]
    for ev in job.get("evals", []):
        for seed in ev.get("seeds", [0]):
            tag = f"{ev['data']}_{ev['run']}_s{seed}"
            out = Path(f"/tmp/out_{tag}")
            t1 = time.time()
            r = subprocess.run([sys.executable, "/work/buildops/judge_eval.py", "--base_url", "http://localhost:8000/v1",
                                "--model", served, "--seed", str(seed), "--out", str(out),
                                "--data", _data_dir(ev["data"]), "--sim_workers", "14", *RUNS[ev["run"]]],
                               capture_output=True, text=True)
            rec = {"rc": r.returncode, "wall_s": round(time.time() - t1), "tail": (r.stdout + r.stderr)[-2500:]}
            keep = keep_root / tag
            keep.mkdir(parents=True, exist_ok=True)
            for name in ("summary.json", "rows.jsonl"):
                if (out / name).exists():
                    rec[name] = (out / name).read_text()
                    (keep / name).write_text(rec[name])
            res["runs"][tag] = rec
            volume.commit()
    if job.get("general"):
        out = Path("/tmp/general")
        r = subprocess.run([sys.executable, "/work/buildops/general_check.py", "--base-url", "http://localhost:8000/v1",
                            "--models", served, "--out", str(out)], capture_output=True, text=True)
        rec = {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-2500:]}
        if (out / "summary.json").exists():
            rec["summary.json"] = (out / "summary.json").read_text()
            (keep_root / "general").mkdir(parents=True, exist_ok=True)
            (keep_root / "general" / "summary.json").write_text(rec["summary.json"])
        res["runs"]["general"] = rec
        volume.commit()
    server.terminate()
    return res


@app.function(image=image, gpu=GPU, cpu=16, memory=32768, volumes={"/mnt/halo": volume}, timeout=75 * 60)
def run_job(job: dict) -> dict:
    return _run(job)


@app.function(image=PREREG_IMAGE, gpu=GPU, cpu=16, memory=32768, volumes={"/mnt/halo": volume}, timeout=75 * 60)
def run_job_prereg(job: dict) -> dict:
    return _run(job)


@app.local_entrypoint()
def main(spec: str, allow_prereg: bool = False):
    jobs = json.load(open(spec))
    uses_prereg = any(ev["data"] in ("fresh", "shift") for j in jobs for ev in j.get("evals", []))
    if uses_prereg and not allow_prereg:
        raise SystemExit("spec touches the pre-registered fresh/shift sets: pass --allow-prereg (final model + base only)")
    fn = run_job_prereg if uses_prereg else run_job
    base = Path(HALO) / "buildops" / "runs" / "eval"
    for res in fn.map(jobs, return_exceptions=True):
        if isinstance(res, BaseException):
            print("EXCEPTION:", repr(res)[:500]); continue
        if "error" in res:
            print(res["name"], "ERROR:", res["error"], res.get("vllm_tail", "")[-1500:]); continue
        print(f"{res['name']}: vLLM ready after {res['ready_s']} s on {res['gpu']}")
        for tag, r in res["runs"].items():
            d = base / f"m_{res['name']}_{tag}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "tail.txt").write_text(r["tail"])
            for name in ("summary.json", "rows.jsonl"):
                if name in r:
                    (d / name).write_text(r[name])
            if "summary.json" in r:
                s = json.loads(r["summary.json"])
                if tag == "general":
                    print("  general", json.dumps(s)[:400])
                else:
                    print("  ", tag, f"{r['wall_s']} s", {k: s.get(k) for k in ("n", "valid_rate", "mean_savings", "unsafe_rate")})
            else:
                print("  ", tag, "rc", r["rc"], r["tail"][-1000:])
