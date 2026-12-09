"""Zero-shot probe: the untrained Nemotron 3.5 Lightning 30B-A3B on our dev set, the judges' way, on one Modal GPU.

One container runs vLLM (our eval_command launch line, Halo's vLLM image) and judge_eval.py against it, so nothing
is exposed outside the container and the simulator runs on the container's CPUs. Weights are cached in the
buildops-halo volume (hf/). Results come back to buildops/runs/eval/lightning_base_<tag>_dev/.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run buildops/modal_probe_lightning.py [--runs greedy,t06,think_greedy]

If the 80-min cap cuts it, finished runs are in the volume: modal volume get buildops-halo /probe_lightning .

Compare with Nano 4B base (greedy -0.6%, T=0.6 +4.0%, reasoning on -16.2%) and v8 (greedy +33.0%), report/02_results.md.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
HALO = "/media/skr/storage/kaggle/halo"
REPO = f"{HALO}/HALO_competition/competition/buildops"
DEV = f"{HALO}/scratch/judge_checkout/eval_data_dev"
GPU = os.environ.get("PROBE_GPU", "H200")

app = modal.App("buildops-lightning-probe")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    # Modal finds the interpreter as `python`; the image only names it python3.
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python",
                  # Modal's client deps; a dry run showed it only adds packages (grpclib, synchronicity, ...)
                  'python3 -m pip install --break-system-packages "modal==1.7.0"')
    .env({"HF_HOME": "/mnt/halo/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_dir(REPO, "/work/competition/buildops",
                   ignore=["eval_data_prereg", "eval_data_prereg/**", "**/__pycache__/**"])
    .add_local_dir(DEV, "/work/eval_data_dev")
)
volume = modal.Volume.from_name("buildops-halo", version=2)

RUNS = {
    "greedy": ["--temperature", "0", "--top_p", "1"],
    "t06": [],  # judge_eval's default: T=0.6, top_p 0.95
    "think_greedy": ["--temperature", "0", "--top_p", "1", "--thinking", "--max_tokens", "8192"],
}


@app.function(image=image, gpu=GPU, cpu=16, memory=65536, volumes={"/mnt/halo": volume}, timeout=80 * 60)  # hard cap ~ $8 (user budget)
def probe(runs: list[str]) -> dict:
    sys.path.insert(0, "/work/competition/buildops")
    from eval_command import launch_args

    Path("/mnt/halo/hf").mkdir(parents=True, exist_ok=True)
    cmd = launch_args(MODEL, 8000, None)
    t0 = time.time()
    log = open("/tmp/vllm.log", "w")
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    res: dict = {"launch": cmd, "gpu": GPU}
    while True:
        if server.poll() is not None:
            res["error"] = f"vLLM exited with {server.returncode}"
            res["vllm_tail"] = Path("/tmp/vllm.log").read_text()[-6000:]
            volume.commit()
            return res
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            break
        except Exception:
            if time.time() - t0 > 2700:
                res["error"] = "vLLM not ready after 2700 s"
                res["vllm_tail"] = Path("/tmp/vllm.log").read_text()[-6000:]
                server.kill()
                return res
            time.sleep(10)
    res["ready_s"] = round(time.time() - t0)
    volume.commit()  # keep the downloaded weights for any later run
    for tag in runs:
        out = Path(f"/tmp/out_{tag}")
        t1 = time.time()
        r = subprocess.run([sys.executable, "/work/competition/buildops/judge_eval.py", "--base_url",
                            "http://localhost:8000/v1", "--model", MODEL, "--seed", "0", "--out", str(out),
                            "--data", "/work/eval_data_dev", "--concurrency", "16", "--sim_workers", "14",
                            *RUNS[tag]], capture_output=True, text=True)
        res[tag] = {"rc": r.returncode, "wall_s": round(time.time() - t1), "tail": (r.stdout + r.stderr)[-3000:],
                    "summary": (out / "summary.json").read_text() if (out / "summary.json").exists() else None,
                    "rows": (out / "rows.jsonl").read_text() if (out / "rows.jsonl").exists() else None}
        keep = Path("/mnt/halo/probe_lightning") / tag
        keep.mkdir(parents=True, exist_ok=True)
        for name in ("summary.json", "rows.jsonl"):
            if (out / name).exists():
                (keep / name).write_text((out / name).read_text())
        (keep / "tail.txt").write_text(res[tag]["tail"])
        volume.commit()
    server.terminate()
    res["vllm_tail"] = Path("/tmp/vllm.log").read_text()[-3000:]
    return res


@app.local_entrypoint()
def main(runs: str = "greedy,t06,think_greedy"):
    res = probe.remote(runs.split(","))
    base = Path(HALO) / "buildops" / "runs" / "eval"
    meta = {k: v for k, v in res.items() if not isinstance(v, dict)}
    (base / "lightning_base_probe_meta.json").write_text(json.dumps(meta, indent=1))
    if "error" in res:
        print("ERROR:", res["error"])
        print(res.get("vllm_tail", "")[-3000:])
        return
    print(f"vLLM ready after {res['ready_s']} s on {res['gpu']}")
    for tag in runs.split(","):
        r = res[tag]
        d = base / f"lightning_base_{tag}_dev"
        d.mkdir(parents=True, exist_ok=True)
        (d / "tail.txt").write_text(r["tail"])
        if r["summary"]:
            (d / "summary.json").write_text(r["summary"])
            (d / "rows.jsonl").write_text(r["rows"] or "")
            s = json.loads(r["summary"])
            keys = ("n", "valid_rate", "mean_savings", "mean_savings_work_days", "mean_savings_other_days",
                    "unsafe_rate")
            print(tag, f"{r['wall_s']} s", {k: s.get(k) for k in keys})
        else:
            print(tag, "rc", r["rc"], r["tail"][-1500:])
