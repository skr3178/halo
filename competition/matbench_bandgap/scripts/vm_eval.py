"""Brev VM side (Halo vLLM image): serve one model with vLLM and run any of: Matbench prompt evals, the general-skills
check, and replay-answer generation. Same request settings as scripts/modal_eval_sft.py and modal_general_gptoss.py.

    python3 vm_eval.py --model PATH_OR_HUB_ID --serve mt|harmony \
        [--eval TAG=PROMPT_DIR ...] [--runs 3] [--general TAG] [--replay PROMPTS.jsonl OUT.jsonl]

--serve mt       Halo's gpt-oss-multiturn.jinja (the training template), greedy, 32 tokens: the like-for-like
                 prompt eval (base and tuned get the same prompt and template). Metal: first-token top-10 log-probs.
--serve harmony  Halo's gpt-oss-harmony.jinja + reasoning parser + text tool parser (how a judge serves the shipped
                 model). --eval here = reasoning effort low, 2,048 tokens; --general = GSM8K + IFEval + tool check;
                 --replay = the model's own final answers to general prompts (reasoning low, greedy).
Run r of --runs N writes out/sft_eval/TAG/ (r = 1) or TAG_rR/ (r > 1), request seed = r - 1.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

W = Path("/mnt/halo")
FILES = ["val_expt_gap", "val_expt_is_metal", "test_expt_gap", "test_expt_is_metal", "fresh_expt_gap",
         "blind_expt_gap", "test_glass", "test_steels"]


def post(body, timeout=900):
    req = urllib.request.Request("http://localhost:8000/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    err = ""
    for i in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:400]
            time.sleep(2 * (i + 1))
    return {"error": err}


def serve(model, mode, log):
    cmd = ["vllm", "serve", model, "--served-model-name", "m", "--port", "8000", "--max-num-seqs", "64",
           "--gpu-memory-utilization", "0.88"]
    if mode == "mt":
        cmd += ["--max-model-len", "4096", "--chat-template", str(W / "tpl/gpt-oss-multiturn.jinja")]
    else:
        cmd += ["--max-model-len", "8192", "--chat-template", str(W / "tpl/gpt-oss-harmony.jinja"),
                "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py", "--reasoning-parser", "openai_gptoss",
                "--enable-auto-tool-choice", "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
                "--tool-call-parser", "gpt_oss_text"]
    print("serve:", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        if p.poll() is not None:
            print(Path(log).read_text()[-4000:])
            raise SystemExit(f"vLLM exited {p.returncode}")
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            print(f"ready after {time.time() - t0:.0f} s", flush=True)
            return p
        except Exception:  # noqa: BLE001
            if time.time() - t0 > 1800:
                p.kill()
                raise SystemExit("vLLM not ready after 1800 s")
            time.sleep(10)


def run_eval(tag, pdir, mode, run):
    out = W / "out/sft_eval" / (tag if run == 1 else f"{tag}_r{run}")
    out.mkdir(parents=True, exist_ok=True)
    for name in [n for n in FILES if (Path(pdir) / f"{n}.jsonl").exists()]:
        items = [json.loads(line) for line in open(Path(pdir) / f"{name}.jsonl")]
        clf = "is_metal" in name or "glass" in name

        def one(it):
            if mode == "mt":
                extra, mt = ({"logprobs": True, "top_logprobs": 10} if clf else {}), 32
            else:
                extra, mt = {"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low"}}, 2048
            r = post({"model": "m", "messages": it["messages"], "temperature": 0, "top_p": 1, "max_tokens": mt,
                      "seed": run - 1, **extra})
            if "error" in r:
                return {"id": it["id"], "error": r["error"]}
            ch = r["choices"][0]
            o = {"id": it["id"], "content": ch["message"].get("content"), "finish": ch.get("finish_reason"),
                 "usage": r.get("usage")}
            if clf and mode == "mt":
                try:
                    o["first_top_logprobs"] = {t["token"]: t["logprob"] for t in ch["logprobs"]["content"][0]["top_logprobs"]}
                except Exception:  # noqa: BLE001
                    o["first_top_logprobs"] = None
            return o

        t0 = time.time()
        with ThreadPoolExecutor(64) as ex:
            res = list(ex.map(one, items))
        (out / f"{name}.jsonl").write_text("\n".join(json.dumps(o) for o in res) + "\n")
        print(f"  {out.name}/{name}: {len(res)} items, {sum('error' in o for o in res)} errors, "
              f"{time.time() - t0:.0f} s", flush=True)


def run_replay(prompts, out_path):
    rows = [json.loads(line) for line in open(prompts)]

    def one(r):
        x = post({"model": "m", "messages": [{"role": "user", "content": r["prompt"]}], "temperature": 0, "top_p": 1,
                  "max_tokens": 3072, "seed": 0, "reasoning_effort": "low",
                  "chat_template_kwargs": {"reasoning_effort": "low"}})
        if "error" in x:
            return {**r, "error": x["error"]}
        ch = x["choices"][0]
        return {**r, "answer": ch["message"].get("content"), "reasoning": ch["message"].get("reasoning_content"),
                "finish": ch.get("finish_reason"), "usage": x.get("usage")}

    t0 = time.time()
    with ThreadPoolExecutor(64) as ex:
        res = list(ex.map(one, rows))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(json.dumps(o) for o in res) + "\n")
    ok = sum(1 for o in res if o.get("finish") == "stop" and (o.get("answer") or "").strip())
    print(f"replay: {len(res)} prompts, {ok} finished answers, {time.time() - t0:.0f} s", flush=True)


def run_general(tag):
    out = W / "out/general" / tag
    out.mkdir(parents=True, exist_ok=True)
    env = {"GEN_DIR": str(W / "general_eval")}
    import os
    r = subprocess.run([sys.executable, str(W / "scripts/general_check_gptoss.py"), "--base-url",
                        "http://localhost:8000/v1", "--models", "m", "--out", str(out)], capture_output=True,
                       text=True, env={**os.environ, **env})
    (out / "general_log.txt").write_text(r.stdout + r.stderr)
    print((r.stdout + r.stderr)[-800:], flush=True)
    r = subprocess.run([sys.executable, str(W / "scripts/tool_check_gptoss.py"), "--base-url",
                        "http://localhost:8000/v1", "--models", "m"], capture_output=True, text=True)
    (out / "tool_check.txt").write_text(r.stdout + r.stderr)
    print((r.stdout + r.stderr)[-600:], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--serve", choices=["mt", "harmony"], required=True)
    ap.add_argument("--eval", nargs="*", default=[])
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--general")
    ap.add_argument("--replay", nargs=2)
    ap.add_argument("--log", default="/tmp/vllm.log")
    a = ap.parse_args()
    t0 = time.time()
    p = serve(a.model, a.serve, a.log)
    try:
        if a.replay:
            run_replay(*a.replay)
        for spec in a.eval:
            tag, pdir = spec.split("=", 1)
            for run in range(1, a.runs + 1):
                run_eval(tag, pdir, a.serve, run)
        if a.general:
            run_general(a.general)
    finally:
        p.terminate()
        try:
            p.wait(60)
        except Exception:  # noqa: BLE001
            p.kill()
    print(f"vm_eval done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
