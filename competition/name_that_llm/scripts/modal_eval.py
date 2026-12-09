"""Name that LLM pilot: score the base model and every LoRA checkpoint in /mnt/halo/checkpoints/<run>/ on the dev
split (540 texts, 30 unseen prompts). One Modal L40S, vLLM from Halo's image, greedy.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run ntl_pilot/scripts/modal_eval.py --run ntl-sft-q1

Raw replies go to runs/<run>/<model>.jsonl; scripts/score.py makes the table.
"""
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

ROOT = "/media/skr/storage/kaggle/halo/ntl_pilot"
BASE = "Qwen/Qwen3-4B-Instruct-2507"
app = modal.App("ntl-eval")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python",
                  'python3 -m pip install --break-system-packages "modal==1.7.0"')
    .env({"HF_HOME": "/mnt/halo/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(f"{ROOT}/data/dev.jsonl", "/work/dev.jsonl")
)
volume = modal.Volume.from_name("ntl-halo", create_if_missing=True, version=2)


def _post(body):
    req = urllib.request.Request("http://localhost:8000/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    err = ""
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:300]
            time.sleep(2)
    return {"error": err}


@app.function(image=image, gpu="L40S", cpu=4, memory=32768, volumes={"/mnt/halo": volume},
              timeout=30 * 60)  # hard cap ~ $1
def evaluate(run: str) -> dict:
    from huggingface_hub import snapshot_download

    t0 = time.time()
    path = snapshot_download(BASE)
    volume.commit()
    ck = Path("/mnt/halo/checkpoints") / run
    adapters = sorted({p.parent for p in ck.glob("**/adapter_config.json")}) if ck.exists() else []
    names = {f"{run}-{a.name}": str(a) for a in adapters}
    cmd = ["vllm", "serve", path, "--served-model-name", "base", "--port", "8000", "--max-model-len", "4096",
           "--max-num-seqs", "64", "--gpu-memory-utilization", "0.85"]
    if names:
        cmd += ["--enable-lora", "--max-lora-rank", "16", "--max-loras", str(len(names)),
                "--lora-modules", *[f"{k}={v}" for k, v in names.items()]]
    server = subprocess.Popen(cmd, stdout=open("/tmp/vllm.log", "w"), stderr=subprocess.STDOUT)
    while True:
        if server.poll() is not None:
            return {"error": f"vLLM exited {server.returncode}", "tail": Path("/tmp/vllm.log").read_text()[-5000:]}
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            break
        except Exception:  # noqa: BLE001
            if time.time() - t0 > 1200:
                server.kill()
                return {"error": "vLLM not ready", "tail": Path("/tmp/vllm.log").read_text()[-5000:]}
            time.sleep(10)
    items = [json.loads(line) for line in open("/work/dev.jsonl")]
    out = {"ready_s": round(time.time() - t0), "models": {}}
    for model in ["base", *names]:
        def one(it):
            r = _post({"model": model, "messages": it["messages"], "temperature": 0, "max_tokens": 16, "seed": 0})
            if "error" in r:
                return {"id": it["id"], "label": it["label"], "error": r["error"]}
            return {"id": it["id"], "label": it["label"], "reply": r["choices"][0]["message"]["content"]}
        with ThreadPoolExecutor(64) as ex:
            rows = list(ex.map(one, items))
        out["models"][model] = "".join(json.dumps(x) + "\n" for x in rows)
    out["total_s"] = round(time.time() - t0)
    server.terminate()
    return out


@app.local_entrypoint()
def main(run: str = "ntl-sft-q1"):
    res = evaluate.remote(run)
    d = Path(ROOT) / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    if "error" in res:
        (d / "vllm_tail.txt").write_text(res.get("tail", ""))
        raise SystemExit(f"ERROR: {res['error']}\n{res.get('tail', '')[-2000:]}")
    for m, text in res["models"].items():
        (d / f"{m}.jsonl").write_text(text)
    print(f"ready {res['ready_s']} s, total {res['total_s']} s; models: {', '.join(res['models'])}")
