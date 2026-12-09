"""Clean-checkout reproduction of the judges' rerun (9 Dec 2026): the committed tree only (git archive of HEAD),
Halo's vLLM image, the manifest's eval_command with no server given (it starts vLLM itself), the model pulled from
the Hugging Face hub. One container per job; each job runs its seeds one after another and times them.

    git -C HALO_competition archive HEAD competition | tar -x -C <dir>
    HF_TOKEN=... modal run buildops/modal_repro.py --src <dir> --jobs '<json list of {model, seeds, name}>'
"""
import json
import os

import modal

SRC = os.environ.get("REPRO_SRC", "/tmp/repro_src")
app = modal.App("buildops-repro")
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0").entrypoint([])
         .run_commands("ln -sf $(command -v python3) /usr/local/bin/python",
                       'python3 -m pip install --break-system-packages "modal==1.7.0"')
         .env({"HF_HOME": "/root/hfcache"})
         .add_local_dir(SRC, "/workspace"))
volume = modal.Volume.from_name("buildops-halo", version=2)


@app.function(image=image, gpu=os.environ.get("REPRO_GPU", "L40S"), cpu=16, memory=32768,
              volumes={"/mnt/halo": volume}, timeout=110 * 60,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def run(job: dict) -> dict:
    import subprocess
    import time
    from pathlib import Path
    res = {"name": job["name"], "runs": {}}
    for seed in job["seeds"]:
        out = f"/tmp/out_s{seed}"
        t0 = time.time()
        r = subprocess.run(["python3", "competition/buildops/eval_command.py", "--model", job["model"],
                            "--seed", str(seed), "--out", out], cwd="/workspace", capture_output=True, text=True)
        rec = {"rc": r.returncode, "wall_s": round(time.time() - t0), "tail": (r.stdout + r.stderr)[-3000:]}
        keep = Path(f"/mnt/halo/repro/{job['name']}_s{seed}")
        keep.mkdir(parents=True, exist_ok=True)
        for f in ("summary.json", "rows.jsonl", "vllm_launch.txt"):
            if Path(out, f).exists():
                rec[f] = Path(out, f).read_text()
                (keep / f).write_text(rec[f])
        (keep / "wall.json").write_text(json.dumps({"rc": rec["rc"], "wall_s": rec["wall_s"]}))
        volume.commit()
        res["runs"][seed] = rec
    return res


@app.local_entrypoint()
def main(jobs: str):
    from pathlib import Path
    base = Path("/media/skr/storage/kaggle/halo/buildops/runs/repro")
    for res in run.map(json.loads(jobs), return_exceptions=True):
        if isinstance(res, BaseException):
            print("EXCEPTION", repr(res)[:800]); continue
        for seed, r in res["runs"].items():
            d = base / f"{res['name']}_s{seed}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "tail.txt").write_text(r["tail"])
            for f in ("summary.json", "rows.jsonl", "vllm_launch.txt"):
                if f in r:
                    (d / f).write_text(r[f])
            s = json.loads(r.get("summary.json", "{}") or "{}")
            print(res["name"], seed, "rc", r["rc"], f"{r['wall_s']} s",
                  {k: s.get(k) for k in ("n", "valid_rate", "mean_savings", "unsafe_rate", "server_startup_s", "temperature")})
            if r["rc"]:
                print(r["tail"][-1500:])
