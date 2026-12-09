"""Expert iteration, step 1 (8 Dec 2026): sample plans for every train day from a model on Modal.

One container: vLLM (our eval_command launch line) + concurrent chat requests. Per prompt: one greedy reply (sample -1)
and N sampled replies (samples 0..N-1, temperature T, top_p 1, fixed seed per item). Raw replies come back; parse them
locally with task.parse_plan, then simulate with modal_search.py::score_jobs.

    python3 -c '...'   # prompts: {"item", "messages"} per line, built locally with task.messages (see run_ei1.sh)
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run buildops/modal_sample.py --model /mnt/halo/checkpoints/x \
        --prompts buildops/runs/ei1/prompts.jsonl --out buildops/runs/ei1/replies.jsonl --n 8 --temperature 0.8
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path

import modal

HALO = "/media/skr/storage/kaggle/halo"
GPU = os.environ.get("SAMPLE_GPU", "L40S")
app = modal.App("buildops-sample")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python",
                  'python3 -m pip install --break-system-packages "modal==1.7.0"')
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_file(f"{HALO}/buildops/eval_command.py", "/work/eval_command.py")
)
volume = modal.Volume.from_name("buildops-halo", version=2)


def _chat(body: dict) -> dict:
    req = urllib.request.Request("http://localhost:8000/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                return json.loads(r.read())
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            time.sleep(3 * (attempt + 1))
    return {"error": err}


@app.function(image=image, gpu=GPU, cpu=8, memory=32768, volumes={"/mnt/halo": volume}, timeout=120 * 60)
def sample(model: str, prompts: list, n: int, temperature: float) -> list:
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, "/work")
    import eval_command
    cmd = eval_command.launch_args(model, 8000, None) + ["--served-model-name", "m", "--max-num-seqs", "128"]
    server = subprocess.Popen(cmd, stdout=open("/tmp/vllm.log", "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        if server.poll() is not None:
            raise RuntimeError("vLLM exited: " + Path("/tmp/vllm.log").read_text()[-3000:])
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5); break
        except Exception:
            if time.time() - t0 > 1200:
                raise RuntimeError("vLLM not ready after 1200 s")
            time.sleep(10)
    print(f"vLLM ready after {time.time() - t0:.0f} s", flush=True)

    def one(p: dict) -> list:
        base = {"model": "m", "messages": p["messages"], "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False}}
        out = []
        g = _chat({**base, "temperature": 0, "top_p": 1})
        out.append({"item": p["item"], "sample": -1, "reply": None if "error" in g else g["choices"][0]["message"].get("content")})
        s = _chat({**base, "temperature": temperature, "top_p": 1.0, "n": n,
                   "seed": 9_100_000 + zlib.crc32(p["item"].encode()) % 100_000})
        choices = [] if "error" in s else s["choices"]
        for i in range(n):
            out.append({"item": p["item"], "sample": i,
                        "reply": choices[i]["message"].get("content") if i < len(choices) else None})
        return out

    rows, t1 = [], time.time()
    with ThreadPoolExecutor(48) as ex:
        for k, r in enumerate(ex.map(one, prompts)):
            rows += r
            if (k + 1) % 250 == 0:
                print(f"  {k + 1}/{len(prompts)} prompts, {(time.time() - t1) / 60:.1f} min", flush=True)
    server.terminate()
    return rows


@app.local_entrypoint()
def main(model: str, prompts: str, out: str, n: int = 8, temperature: float = 0.8, limit: int = 0):
    ps = [json.loads(l) for l in open(prompts)]
    if limit:
        ps = ps[:limit]
    rows = sample.remote(model, ps, n, temperature)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} replies ({sum(r['reply'] is None for r in rows)} empty) -> {out}")
