"""General-skills gate for the Matbench gpt-oss entry: base gpt-oss-20b vs our fine-tuned checkpoints, served the way
a judge would serve the shipped model: gpt-oss harmony chat template (Halo's gpt-oss-harmony.jinja, NOT the
no-reasoning training template), reasoning parser and text tool parser from Halo's vLLM image.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal_general_gptoss.py \
        --specs "base=unsloth/gpt-oss-20b-BF16,v1e2=/mnt/halo/checkpoints/matbench-gptoss-sft-v1/checkpoint-644"

Per model: GSM8K (300, seeded shuffle) + IFEval (our re-implementation) + 32-case tool check, each with reasoning
effort medium (T=0.6) and low (greedy). Copies of the main entry's checks: scripts/general_check_gptoss.py,
scripts/tool_check_gptoss.py. Results: runs/general/<tag>/ and volume /matbench_general/<tag>/.
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

ROOT = "/media/skr/storage/kaggle/halo/matbench_probe"
HALO = "/media/skr/storage/kaggle/halo"

app = modal.App("matbench-general")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python",
                  'python3 -m pip install --break-system-packages "modal==1.7.0"')
    .env({"HF_HOME": "/mnt/halo/hf", "HF_XET_HIGH_PERFORMANCE": "1", "GEN_DIR": "/work/general_eval"})
    .add_local_file(f"{HALO}/halo-repo/jinja-templates/gpt-oss/gpt-oss-harmony.jinja", "/work/gpt-oss-harmony.jinja")
    .add_local_file(f"{ROOT}/scripts/general_check_gptoss.py", "/work/general_check_gptoss.py")
    .add_local_file(f"{ROOT}/scripts/tool_check_gptoss.py", "/work/tool_check_gptoss.py")
    .add_local_dir(f"{HALO}/scratch/general_eval", "/work/general_eval")
)
volume = modal.Volume.from_name("buildops-halo", version=2)


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={"/mnt/halo": volume},
              timeout=45 * 60)  # hard cap per model ~$3.3
def check(tag: str, model: str) -> dict:
    res = {"tag": tag, "model": model}
    t0 = time.time()
    cmd = ["vllm", "serve", model, "--served-model-name", tag, "--port", "8000", "--max-model-len", "8192",
           "--max-num-seqs", "64", "--gpu-memory-utilization", "0.88",
           "--chat-template", "/work/gpt-oss-harmony.jinja",
           "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss",
           "--enable-auto-tool-choice", "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
           "--tool-call-parser", "gpt_oss_text"]
    res["launch"] = cmd
    server = subprocess.Popen(cmd, stdout=open("/tmp/vllm.log", "w"), stderr=subprocess.STDOUT)
    while True:
        if server.poll() is not None:
            res["error"] = f"vLLM exited {server.returncode}"
            res["vllm_tail"] = Path("/tmp/vllm.log").read_text()[-6000:]
            return res
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            break
        except Exception:  # noqa: BLE001
            if time.time() - t0 > 1500:
                res["error"] = "not ready after 1500 s"
                res["vllm_tail"] = Path("/tmp/vllm.log").read_text()[-6000:]
                server.kill()
                return res
            time.sleep(10)
    res["ready_s"] = round(time.time() - t0)
    keep = Path("/mnt/halo/matbench_general") / tag
    keep.mkdir(parents=True, exist_ok=True)
    out = Path("/tmp/general")
    r = subprocess.run([sys.executable, "/work/general_check_gptoss.py", "--base-url", "http://localhost:8000/v1",
                        "--models", tag, "--out", str(out)], capture_output=True, text=True)
    res["general_tail"] = (r.stdout + r.stderr)[-3000:]
    for f in out.glob("**/*"):
        if f.is_file():
            res.setdefault("files", {})[str(f.relative_to(out))] = f.read_text()
            (keep / f.name).write_text(f.read_text())
    r = subprocess.run([sys.executable, "/work/tool_check_gptoss.py", "--base-url", "http://localhost:8000/v1",
                        "--models", tag], capture_output=True, text=True)
    res["tool_out"] = (r.stdout + r.stderr)[-3000:]
    (keep / "tool_check.txt").write_text(res["tool_out"])
    volume.commit()
    res["total_s"] = round(time.time() - t0)
    server.terminate()
    return res


@app.local_entrypoint()
def main(specs: str):
    jobs = [tuple(s.split("=", 1)) for s in specs.split(",")]
    calls = [check.spawn(t, m) for t, m in jobs]
    for (tag, _), c in zip(jobs, calls):
        d = Path(ROOT) / "runs" / "general" / tag
        d.mkdir(parents=True, exist_ok=True)
        try:
            res = c.get()
        except Exception as e:  # noqa: BLE001
            print(tag, "EXCEPTION", repr(e)[:600])
            continue
        (d / "result.json").write_text(json.dumps(res, indent=1))
        if "error" in res:
            print(tag, "ERROR", res["error"])
            print(res.get("vllm_tail", "")[-2500:])
            continue
        for name, text in res.get("files", {}).items():
            (d / Path(name).name).write_text(text)
        print(f"== {tag}: ready {res['ready_s']} s, total {res['total_s']} s")
        print(res["general_tail"][-1200:])
        print(res["tool_out"])
