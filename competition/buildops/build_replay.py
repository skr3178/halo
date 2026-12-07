"""General replay rows: the base model's own answers to ordinary chat prompts, mixed into training so the
fine-tune does not drift on everything else (the judges' general check penalises regressions).

    cd <starter kit> && .venv/bin/python /media/skr/storage/kaggle/halo/buildops/build_replay.py --out <file.jsonl>

Prompts: first user turns from HuggingFaceH4/ultrachat_200k (train_sft). Half the answers are generated with
reasoning on and keep it inline as <think>...</think>, half with reasoning off, so neither mode is trained away.
Only answers that finished (no length cut-off) are kept.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

ULTRACHAT = "/media/skr/storage/kaggle/halo/scratch/hf/hub/datasets--HuggingFaceH4--ultrachat_200k/snapshots/*/data/train_sft-00000-*.parquet"


def generate(base_url: str, model: str, prompt: str, seed: int, thinking: bool) -> dict | None:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.6, "top_p": 0.95,
            "max_tokens": 3072 if thinking else 1536, "seed": seed, "chat_template_kwargs": {"enable_thinking": thinking}}
    req = urllib.request.Request(base_url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            out = json.loads(resp.read())
    except Exception:
        return None
    ch = out["choices"][0]
    if ch.get("finish_reason") != "stop" or not ch["message"].get("content"):
        return None
    content = ch["message"]["content"].strip()
    reasoning = ch["message"].get("reasoning_content") or ch["message"].get("reasoning")
    if thinking:
        if not reasoning:
            return None
        content = f"<think>\n{reasoning.strip()}\n</think>\n{content}"
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": content}],
            "id": f"replay/{seed}", "thinking": thinking}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--base-url", default="http://localhost:8011/v1")
    ap.add_argument("--model", default="nano4b")
    args = ap.parse_args()
    df = pd.read_parquet(glob.glob(ULTRACHAT)[0], columns=["prompt"])
    prompts = [p for p in df["prompt"].tolist() if 20 <= len(p) <= 2000]
    rng = random.Random(0)
    picks = rng.sample(prompts, args.n)
    jobs = [(p, 7_000_000 + i, i % 2 == 0) for i, p in enumerate(picks)]
    with ThreadPoolExecutor(32) as ex:
        rows = [r for r in ex.map(lambda j: generate(args.base_url, args.model, *j), jobs) if r]
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} replay rows of {len(jobs)} prompts ({sum(r['thinking'] for r in rows)} with reasoning) -> {args.out}")


if __name__ == "__main__":
    main()
