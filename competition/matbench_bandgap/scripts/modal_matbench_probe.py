"""Few-shot / zero-shot Matbench probe (expt_gap, expt_is_metal; official fold 0) of untrained candidate models
for a second Halo entry. One Modal GPU per model, vLLM from Halo's image, all models in parallel.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal_matbench_probe.py [--models qwen35_9b,ministral3_8b,gptoss_20b]

Prompts come from prep.py (prompts/*.jsonl). Raw replies are saved to runs/<model>/ locally and to
/matbench_probe/<model>/ in the buildops-halo volume; score.py turns them into the table.
"""
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

ROOT = "/media/skr/storage/kaggle/halo/matbench_probe"

app = modal.App("matbench-probe")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python",
                  'python3 -m pip install --break-system-packages "modal==1.7.0"')
    .env({"HF_HOME": "/mnt/halo/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_dir(f"{ROOT}/prompts", "/work/prompts")
)
volume = modal.Volume.from_name("buildops-halo", version=2)

COMMON = ["--max-model-len", "8192", "--max-num-seqs", "64", "--gpu-memory-utilization", "0.85"]
MODELS = {
    # key: (hf repo, gpu, extra vllm flags, extra request body, max_tokens, snapshot ignore patterns)
    "qwen35_9b": ("Qwen/Qwen3.5-9B", "L40S",
                  ["--reasoning-parser", "qwen3", "--no-enable-prefix-caching"],
                  {"chat_template_kwargs": {"enable_thinking": False}}, 256, []),
    "ministral3_8b": ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "L40S",
                      ["--tokenizer-mode", "mistral", "--config-format", "mistral", "--load-format", "mistral",
                       "--limit-mm-per-prompt", '{"image": 0}'],
                      {}, 256, ["model-0000*", "model.safetensors.index.json"]),
    "gptoss_20b": ("openai/gpt-oss-20b", "H100",
                   ["--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
                    "--reasoning-parser", "openai_gptoss"],
                   {"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low"}}, 2048,
                   ["original/*", "metal/*"]),
}
TASKS = ["expt_gap", "expt_is_metal"]
VARIANTS = ["zs", "knn"]


def _post(body: dict) -> dict:
    req = urllib.request.Request("http://localhost:8000/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:500]
            time.sleep(2)
    return {"error": err}


@app.function(image=image, cpu=4, memory=32768, volumes={"/mnt/halo": volume},
              timeout=40 * 60)  # hard cap per model: L40S ~$1.4, H100 ~$2.8
def probe(key: str) -> dict:
    from huggingface_hub import snapshot_download

    repo, gpu, flags, extra, max_tokens, ignore = MODELS[key]
    res: dict = {"key": key, "model": repo}
    t0 = time.time()
    path = snapshot_download(repo, ignore_patterns=ignore or None)
    volume.commit()
    res["download_s"] = round(time.time() - t0)
    cmd = ["vllm", "serve", path, "--served-model-name", key, "--port", "8000", *COMMON, *flags]
    res["launch"] = cmd
    log = open("/tmp/vllm.log", "w")
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    while True:
        if server.poll() is not None:
            res["error"] = f"vLLM exited with {server.returncode}"
            res["vllm_tail"] = Path("/tmp/vllm.log").read_text()[-6000:]
            return res
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            break
        except Exception:  # noqa: BLE001
            if time.time() - t0 > 1500:
                res["error"] = "vLLM not ready after 1500 s"
                res["vllm_tail"] = Path("/tmp/vllm.log").read_text()[-6000:]
                server.kill()
                return res
            time.sleep(10)
    res["ready_s"] = round(time.time() - t0)
    keep = Path("/mnt/halo/matbench_probe") / key
    keep.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        items = [json.loads(line) for line in open(f"/work/prompts/{task}_fold0.jsonl")]
        for var in VARIANTS:
            t1 = time.time()

            def one(it):
                body = {"model": key, "messages": it[var], "temperature": 0, "top_p": 1,
                        "max_tokens": max_tokens, "seed": 0, **extra}
                r = _post(body)
                if "error" in r:
                    return {"id": it["id"], "error": r["error"]}
                ch = r["choices"][0]
                msg = ch["message"]
                return {"id": it["id"], "content": msg.get("content"),
                        "reasoning_chars": len(msg.get("reasoning_content") or msg.get("reasoning") or ""),
                        "finish": ch.get("finish_reason"), "usage": r.get("usage")}

            with ThreadPoolExecutor(64) as ex:
                out = list(ex.map(one, items))
            name = f"{task}_{var}.jsonl"
            text = "\n".join(json.dumps(o) for o in out) + "\n"
            (keep / name).write_text(text)
            volume.commit()
            res[f"{task}_{var}"] = {"wall_s": round(time.time() - t1), "rows": text}
    res["total_s"] = round(time.time() - t0)
    server.terminate()
    return res


@app.local_entrypoint()
def main(models: str = "qwen35_9b,ministral3_8b,gptoss_20b"):
    keys = models.split(",")
    calls = [probe.with_options(gpu=MODELS[k][1]).spawn(k) for k in keys]
    for k, c in zip(keys, calls):
        try:
            res = c.get()
        except Exception as e:  # noqa: BLE001
            print(k, "EXCEPTION:", repr(e)[:800])
            continue
        d = Path(ROOT) / "runs" / k
        d.mkdir(parents=True, exist_ok=True)
        if "error" in res:
            print(k, "ERROR:", res["error"])
            (d / "vllm_tail.txt").write_text(res.get("vllm_tail", ""))
            print(res.get("vllm_tail", "")[-2500:])
            continue
        print(f"{k}: download {res['download_s']} s, ready {res['ready_s']} s, total {res['total_s']} s")
        for task in TASKS:
            for var in VARIANTS:
                r = res[f"{task}_{var}"]
                (d / f"{task}_{var}.jsonl").write_text(r["rows"])
                print(f"   {task}_{var}: {r['wall_s']} s")
