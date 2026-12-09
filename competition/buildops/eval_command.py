"""eval_command: one run of our evaluation, on one model and one seed.

Against a vLLM server started with our launch line (the organisers' preferred setup):

    VLLM_SERVER_URL=http://<host>:8000/v1 python3 competition/buildops/eval_command.py --model <served name> --seed 0

With no server given, it starts vLLM itself with the same launch line (in Halo's vLLM image), runs, and stops it:

    python3 competition/buildops/eval_command.py --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --seed 0   # base
    python3 competition/buildops/eval_command.py --model <our merged model, HF id or folder> --seed 0     # ours
    python3 competition/buildops/eval_command.py --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 \\
        --adapter <adapter, HF id or folder> --seed 0                                                    # base + LoRA

The launch line (printed by --print_launch, written to <out>/vllm_launch.txt):

    vllm serve <model> --port 8000 <VLLM_FLAGS below> [--enable-lora --max-lora-rank 16 --lora-modules buildops=<adapter>]

With an adapter, the served name is "buildops": pass --model buildops when you start the server yourself.
Sampling: greedy (temperature 0, top_p 1) by default. The final model's safety only holds greedy; the base model is
run with the same setting. Override with --temperature / --top_p.
Repeatability: requests go one at a time by default, and the checkpoint should be merged weights. Even so, greedy
decoding is not bit-repeatable on every GPU: on Modal's L40S (9 Dec) two runs of the final model on the 193 test items
agreed on 30 plans and differed slightly on the rest; the mean moved 0.4 points (+26.9% vs +26.5%) and no run was
unsafe. Seeds do not change greedy requests; repeats measure this run-to-run noise.
Everything else goes to judge_eval.py, e.g. --candidates 4 (best of 4), --splits test, --limit 20, --out <dir>.
Results: <out>/summary.json (headline: mean_savings) and <out>/rows.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Halo's vLLM image 1.3.0. Tool calling stays on so the same server also serves a general check with tools.
# Prefix caching is off: with it on (vLLM's default for this model, Mamba cache mode "align"), the same greedy request
# gave 2-5 different plans in 5 tries on 7 Dec, so reruns would not reproduce.
VLLM_FLAGS = ["--max-model-len", "16384", "--max-num-seqs", "64", "--gpu-memory-utilization", "0.85",
              "--trust-remote-code", "--mamba_ssm_cache_dtype", "float32", "--reasoning-parser", "nemotron_v3",
              "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--no-enable-prefix-caching"]
LORA_FLAGS = ["--enable-lora", "--max-lora-rank", "16", "--max-loras", "1"]
LORA_NAME = "buildops"


def launch_args(model: str, port: int, adapter: str | None) -> list[str]:
    args = ["vllm", "serve", model, "--port", str(port), *VLLM_FLAGS]
    if adapter:
        args += [*LORA_FLAGS, "--lora-modules", f"{LORA_NAME}={adapter}"]
    return args


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ready(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="served model name (with a server), or HF id / folder to serve")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adapter", default=None, help="LoRA adapter (HF id or folder) on top of --model; self-serve only")
    ap.add_argument("--base_url", default=os.environ.get("VLLM_SERVER_URL"),
                    help="OpenAI-compatible endpoint, e.g. http://host:8000/v1 (default: $VLLM_SERVER_URL)")
    ap.add_argument("--out", default=None, help="default: eval_out/<model>_seed<seed>")
    ap.add_argument("--startup_timeout", type=int, default=1800)
    ap.add_argument("--concurrency", type=int, default=1,
                    help="requests in flight; 1 (default) makes greedy reruns repeatable: vLLM's output for a request "
                         "depends on what else is in the batch")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (default, the shipped setting)")
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--print_launch", action="store_true", help="print the vLLM launch line and exit")
    args, rest = ap.parse_known_args()

    if args.print_launch:
        print(shlex.join(launch_args(args.model, 8000, args.adapter)))
        return
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", (args.adapter or args.model).rstrip("/").split("/")[-1])
    out = Path(args.out or f"eval_out/{name}_seed{args.seed}").resolve()
    out.mkdir(parents=True, exist_ok=True)

    server, served, base_url = None, args.model, args.base_url
    t0 = time.time()
    if base_url:
        if not base_url.rstrip("/").endswith("/v1"):
            base_url = base_url.rstrip("/") + "/v1"
    else:
        port = _free_port()
        cmd = launch_args(args.model, port, args.adapter)
        (out / "vllm_launch.txt").write_text(shlex.join(cmd) + "\n")
        print("starting vLLM:", shlex.join(cmd), flush=True)
        log = open(out / "vllm.log", "w")
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        base_url = f"http://127.0.0.1:{port}/v1"
        served = LORA_NAME if args.adapter else args.model
        while not _ready(base_url):
            if server.poll() is not None:
                sys.exit(f"vLLM exited with code {server.returncode}; see {out / 'vllm.log'}")
            if time.time() - t0 > args.startup_timeout:
                server.terminate()
                sys.exit(f"vLLM not ready after {args.startup_timeout} s; see {out / 'vllm.log'}")
            time.sleep(5)
    startup_s = round(time.time() - t0)
    print(f"server ready at {base_url} ({startup_s} s); model {served}, seed {args.seed}", flush=True)

    try:
        r = subprocess.run([sys.executable, str(HERE / "judge_eval.py"), "--base_url", base_url, "--model", served,
                            "--seed", str(args.seed), "--out", str(out), "--concurrency", str(args.concurrency),
                            "--temperature", str(args.temperature), "--top_p", str(args.top_p), *rest])
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
    summary = out / "summary.json"
    if r.returncode == 0 and summary.exists():
        s = json.loads(summary.read_text())
        s["server_startup_s"] = startup_s
        s["served_model"] = served
        s["self_served"] = server is not None
        summary.write_text(json.dumps(s, indent=1))
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
