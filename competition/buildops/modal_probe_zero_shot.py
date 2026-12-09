"""Zero-shot probes of other untrained models on our dev set (115 items), the judges' way, one Modal GPU per model.

Each container runs vLLM (Halo's vLLM image) and judge_eval.py against it, so nothing is exposed outside the
container and the simulator runs on the container's CPUs. Models run in parallel. Results go to
buildops/runs/eval/zs_<model>_<tag>_dev/ locally and to /probe_zero_shot/ in the buildops-halo volume.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run buildops/modal_probe_zero_shot.py \
        --models Qwen/Qwen3-4B-Instruct-2507,Qwen/Qwen3-8B,Qwen/Qwen3.5-9B [--runs greedy,t06] [--gpu L40S]

Same prompt, same eval and same settings as our Nano runs: compare with Nano 4B base (greedy -0.6%, T=0.6 +4.0%)
and v8 (greedy +32.5%; +28.7% with unsafe days at -100%), report/02_results.md.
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
DEV = f"{HALO}/scratch/judge_checkout/eval_data_dev"
GPU = os.environ.get("PROBE_GPU", "L40S")

app = modal.App("buildops-zero-shot-probe")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    # Modal finds the interpreter as `python`; the image only names it python3. Then Modal's client deps.
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python",
                  'python3 -m pip install --break-system-packages "modal==1.7.0"')
    .env({"HF_HOME": "/mnt/halo/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_dir(REPO, "/work/competition/buildops",
                   ignore=["eval_data_prereg", "eval_data_prereg/**", "**/__pycache__/**"])
    .add_local_dir(DEV, "/work/eval_data_dev")
)
volume = modal.Volume.from_name("buildops-halo", version=2)

QWEN_FLAGS = ["--max-model-len", "16384", "--max-num-seqs", "64", "--gpu-memory-utilization", "0.85",
              "--reasoning-parser", "qwen3", "--no-enable-prefix-caching"]
RUNS = {
    "greedy": ["--temperature", "0", "--top_p", "1"],
    "t06": [],  # judge_eval's default: T=0.6, top_p 0.95
}


@app.function(image=image, gpu=GPU, cpu=16, memory=32768, volumes={"/mnt/halo": volume},
              timeout=45 * 60)  # hard cap per model, ~$2.50 at L40S + 16 CPU
def probe(model: str, runs: list[str]) -> dict:
    Path("/mnt/halo/hf").mkdir(parents=True, exist_ok=True)
    cmd = ["vllm", "serve", model, "--port", "8000", *QWEN_FLAGS]
    t0 = time.time()
    log = open("/tmp/vllm.log", "w")
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    res: dict = {"model": model, "launch": cmd, "gpu": GPU}
    while True:
        if server.poll() is not None:
            res["error"] = f"vLLM exited with {server.returncode}"
            res["vllm_tail"] = Path("/tmp/vllm.log").read_text()[-5000:]
            return res
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            break
        except Exception:
            if time.time() - t0 > 1500:
                res["error"] = "vLLM not ready after 1500 s"
                res["vllm_tail"] = Path("/tmp/vllm.log").read_text()[-5000:]
                server.kill()
                return res
            time.sleep(10)
    res["ready_s"] = round(time.time() - t0)
    volume.commit()
    safe = model.replace("/", "_")
    for tag in runs:
        out = Path(f"/tmp/out_{tag}")
        t1 = time.time()
        r = subprocess.run([sys.executable, "/work/competition/buildops/judge_eval.py", "--base_url",
                            "http://localhost:8000/v1", "--model", model, "--seed", "0", "--out", str(out),
                            "--data", "/work/eval_data_dev", "--concurrency", "16", "--sim_workers", "14",
                            *RUNS[tag]], capture_output=True, text=True)
        res[tag] = {"rc": r.returncode, "wall_s": round(time.time() - t1), "tail": (r.stdout + r.stderr)[-3000:],
                    "summary": (out / "summary.json").read_text() if (out / "summary.json").exists() else None,
                    "rows": (out / "rows.jsonl").read_text() if (out / "rows.jsonl").exists() else None}
        keep = Path("/mnt/halo/probe_zero_shot") / safe / tag
        keep.mkdir(parents=True, exist_ok=True)
        for name in ("summary.json", "rows.jsonl"):
            if (out / name).exists():
                (keep / name).write_text((out / name).read_text())
        volume.commit()
    server.terminate()
    return res


@app.local_entrypoint()
def main(models: str = "Qwen/Qwen3-4B-Instruct-2507,Qwen/Qwen3-8B,Qwen/Qwen3.5-9B", runs: str = "greedy,t06"):
    tags = runs.split(",")
    base = Path(HALO) / "buildops" / "runs" / "eval"
    for res in probe.starmap([(m, tags) for m in models.split(",")], return_exceptions=True):
        if isinstance(res, BaseException):
            print("EXCEPTION:", repr(res)[:500])
            continue
        safe = res["model"].replace("/", "_")
        if "error" in res:
            print(res["model"], "ERROR:", res["error"])
            print(res.get("vllm_tail", "")[-2000:])
            continue
        print(f"{res['model']}: vLLM ready after {res['ready_s']} s on {res['gpu']}")
        for tag in tags:
            r = res[tag]
            d = base / f"zs_{safe}_{tag}_dev"
            d.mkdir(parents=True, exist_ok=True)
            (d / "tail.txt").write_text(r["tail"])
            if r["summary"]:
                (d / "summary.json").write_text(r["summary"])
                (d / "rows.jsonl").write_text(r["rows"] or "")
                s = json.loads(r["summary"])
                keys = ("n", "valid_rate", "mean_savings", "unsafe_rate")
                print("  ", tag, f"{r['wall_s']} s", {k: s.get(k) for k in keys})
            else:
                print("  ", tag, "rc", r["rc"], r["tail"][-1200:])
