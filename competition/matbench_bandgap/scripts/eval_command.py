"""Score one model on the Matbench band-gap entry's eval data (the judges' eval_command).

    python3 competition/matbench_bandgap/scripts/eval_command.py --model MODEL --seed S [--out DIR, default /tmp/matbench_eval_out]

MODEL: Hub ID or folder (base: unsloth/gpt-oss-20b-BF16; ours: sangramrout/gpt-oss-20b-Halo-BandGap). With
VLLM_SERVER_URL set (an OpenAI-compatible vLLM server already serving MODEL with Halo's gpt-oss multiturn template)
it uses that server; otherwise it starts `vllm serve` itself (Halo vLLM image, one GPU) and stops it at the end.

Settings (as in RESULTS.md): Halo's jinja-templates/gpt-oss/gpt-oss-multiturn.jinja, greedy, max 32 tokens, request
seed S; classification tasks score P(answer) from the first token's top-10 log-probs. Six eval sets from eval_data/:
Matbench split-0 test for expt_gap, expt_is_metal, glass and steels, plus the Fresh (139) and Blind (451) literature
band-gap sets. An unreadable band-gap answer counts as 0 eV. Prints one JSON object; the headline is
expt_gap_test_mae (eV, lower is better). Needs only the Python standard library.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "eval_data"
REPO = HERE.parents[2]
IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TEMPLATE = REPO / "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja"
NUM = re.compile(r"-?\d+(?:\.\d+)?")
SETS = {  # file -> kind
    "test_expt_gap": "gap", "test_expt_is_metal": "metal", "test_glass": "glass", "test_steels": "steels",
    "fresh_expt_gap": "gap", "blind_expt_gap": "gap"}


def post(url, body, timeout=600):
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    err = ""
    for i in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:300]
            time.sleep(2 * (i + 1))
    return {"error": err}


def start_server(model, log):
    cmd = ["vllm", "serve", model, "--served-model-name", "m", "--port", "8000", "--max-num-seqs", "64",
           "--gpu-memory-utilization", "0.88", "--max-model-len", "4096", "--chat-template", str(TEMPLATE)]
    try:
        p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    except FileNotFoundError:
        sys.exit("vllm not found: run this in Halo's vLLM image " + IMAGE + ", or set VLLM_SERVER_URL")
    t0 = time.time()
    while True:
        if p.poll() is not None:
            sys.stderr.write(Path(log).read_text()[-3000:])
            raise SystemExit(f"vLLM exited {p.returncode}")
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            print(f"vLLM ready after {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
            return p
        except Exception:  # noqa: BLE001
            if time.time() - t0 > 1800:
                p.kill()
                raise SystemExit("vLLM not ready after 1800 s")
            time.sleep(10)


def served_name(url):
    with urllib.request.urlopen(url + "/models", timeout=10) as r:
        return json.loads(r.read())["data"][0]["id"]


def p_first(r, yes, no):
    """P(first answer token starts with `yes`) vs `no`, from top-10 log-probs; the reply text if none recorded."""
    t = r.get("lp") or {}
    a = sum(math.exp(v) for k, v in t.items() if k.strip().lower().startswith(yes))
    b = sum(math.exp(v) for k, v in t.items() if k.strip().lower().startswith(no))
    if a + b > 0:
        return a / (a + b)
    c = (r.get("content") or "").strip().lower()
    return 1.0 if c.startswith(yes) else 0.0 if c.startswith(no) else 0.5


def auc(y, p):
    order = sorted(range(len(y)), key=lambda j: p[j])
    ranks, i = [0.0] * len(y), 0
    while i < len(order):
        k = i
        while k + 1 < len(order) and p[order[k + 1]] == p[order[i]]:
            k += 1
        for j in range(i, k + 1):
            ranks[order[j]] = (i + k) / 2 + 1
        i = k + 1
    pos = sum(y)
    neg = len(y) - pos
    return (sum(r for r, t in zip(ranks, y) if t) - pos * (pos + 1) / 2) / (pos * neg)


def score(kind, rows, items):
    tgt = {it["id"]: it["target"] for it in items}
    if kind in ("gap", "steels"):
        err = []
        for r in rows:
            m = NUM.findall(r.get("content") or "")
            v = float(m[-1]) if m else 0.0
            err.append(abs((max(0.0, v) if kind == "gap" else v) - tgt[r["id"]]))
        return {"mae": round(sum(err) / len(err), 4), "n": len(rows), "unreadable": sum(not NUM.findall(r.get("content") or "") for r in rows)}
    yes, no = ("non", "metal") if kind == "metal" else ("yes", "no")
    if kind == "metal":  # P(metal) = 1 - P(starts with "non")
        p = [1 - p_first(r, "non", "metal") for r in rows]
    else:
        p = [p_first(r, yes, no) for r in rows]
    y = [bool(tgt[r["id"]]) for r in rows]
    return {"roc_auc": round(auc(y, p), 4), "n": len(rows), "no_logprobs": sum(not r.get("lp") for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/tmp/matbench_eval_out")  # outside the repository tree
    a = ap.parse_args()
    url = os.environ.get("VLLM_SERVER_URL", "").rstrip("/")
    proc = None
    if not url:
        proc = start_server(a.model, "/tmp/matbench_vllm.log")
        url = "http://localhost:8000/v1"
    name = served_name(url)
    out = Path(a.out) / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    result = {"model": a.model, "seed": a.seed}
    t0 = time.time()
    try:
        for f, kind in SETS.items():
            items = [json.loads(line) for line in open(DATA / f"{f}.jsonl")]
            clf = kind in ("metal", "glass")

            def one(it):
                body = {"model": name, "messages": it["messages"], "temperature": 0, "top_p": 1, "max_tokens": 32,
                        "seed": a.seed, **({"logprobs": True, "top_logprobs": 10} if clf else {})}
                r = post(url, body)
                if "error" in r:
                    return {"id": it["id"], "content": None, "error": r["error"]}
                ch = r["choices"][0]
                o = {"id": it["id"], "content": ch["message"].get("content")}
                if clf:
                    try:
                        o["lp"] = {t["token"]: t["logprob"] for t in ch["logprobs"]["content"][0]["top_logprobs"]}
                    except Exception:  # noqa: BLE001
                        o["lp"] = None
                return o

            with ThreadPoolExecutor(64) as ex:
                rows = list(ex.map(one, items))
            (out / f"{f}.jsonl").write_text("\n".join(json.dumps(o) for o in rows) + "\n")
            result[f] = score(kind, rows, items)
            result[f]["errors"] = sum("error" in o for o in rows)
    finally:
        if proc:
            proc.terminate()
            try:
                proc.wait(60)
            except Exception:  # noqa: BLE001
                proc.kill()
    result["expt_gap_test_mae"] = result["test_expt_gap"]["mae"]
    result["seconds"] = round(time.time() - t0)
    (out / "scores.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
