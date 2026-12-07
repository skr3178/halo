"""Broader general replay: the BASE model's own answers to math, constrained-writing, knowledge and reasoning
prompts, in both reasoning modes. Mixed into training so the fine-tune keeps what the base model could already do.

Why: SFT v4 (348 chat-style replay rows) kept GSM8K with reasoning on (93.0% vs 92.7%) but fell from 71.7% to
46.3% with reasoning off: every task row is a reasoning-off row with a terse answer, so the model stopped writing
out its working. Replay has to cover "reasoning off, but work it out in the answer".

    set -a; . ~/.nebius/token-factory.env; set +a
    python3 buildops/build_replay2.py prompts --out scratch/buildops_data/sft/replay2_prompts.jsonl
    python3 buildops/build_replay2.py answers --prompts scratch/buildops_data/sft/replay2_prompts.jsonl \
        --out scratch/buildops_data/sft/replay_v2.jsonl

prompts: an open model on Nebius Token Factory writes the prompts (no answers). Prompts that are close to a GSM8K
test question or an IFEval prompt (word-set Jaccard >= 0.5) are dropped, so our general check stays unseen.
answers: the base Nano 4B answers each prompt on the local vLLM server, 60% with reasoning off and 40% with
reasoning on (kept inline as <think>...</think>). Only answers that finished are kept.

Third set (replay_v3), after v6 still gave more one-line answers than the base on math with reasoning off:
more math and reasoning prompts, each math prompt ending with a request for how to state the final answer
(8 wordings, none of them the one our general check uses), 80% reasoning off, and reasoning-off math answers
kept only when they show the working (>= 80 characters).

    python3 buildops/build_replay2.py prompts --kinds math reasoning --exclude .../replay2_prompts.jsonl \
        --out .../replay3_prompts.jsonl
    python3 buildops/build_replay2.py answers --prompts .../replay3_prompts.jsonl --format-lines --think-share 0.2 \
        --min-worked-chars 80 --seed 3 --seed-base 9000000 --id-prefix replay3 --out .../replay_v3.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GEN = Path("/media/skr/storage/kaggle/halo/scratch/general_eval")
NEBIUS = "https://api.tokenfactory.nebius.com/v1"

# kind: (calls, instruction, topic hints cycled over the calls)
KINDS = {
    "math": (15, "word problems that need two to five steps of arithmetic (grade-school to middle-school level). "
                 "State all the numbers needed. Do not include the answer or a solution.",
             ["shopping and discounts", "travel, speed and time", "recipes and ratios", "savings, wages and interest",
              "fractions of a group", "percentages and tax", "ages and comparisons", "areas and perimeters",
              "work rates and schedules", "sports scores and statistics", "farming and harvests", "school and classrooms",
              "unit conversions", "sharing and remainders", "mixed everyday situations"]),
    "instruct": (12, "requests for a short piece of writing or an answer, each with one to three explicit, checkable "
                     "constraints on the reply (for example a length limit or minimum, a required or banned word, a "
                     "number of bullet points or paragraphs, a required format such as JSON or a title, a required "
                     "opening or closing phrase, a casing rule). Vary the task and the constraints.",
                 ["emails and letters", "product descriptions", "explanations for a child", "summaries of a topic",
                  "poems and short stories", "lists and plans", "advice and how-to", "reviews and opinions",
                  "social media posts", "speeches and announcements", "definitions and comparisons", "dialogues"]),
    "knowledge": (6, "factual questions with a definite answer that an educated adult could check.",
                  ["physics, chemistry and biology", "world history", "geography and countries",
                   "computing and technology", "health and the human body", "economics, law and civics"]),
    "reasoning": (5, "short tasks that need careful step-by-step thinking: logic puzzles, small coding tasks "
                     "(write or fix a short function), reading a small table of numbers given in the prompt, or "
                     "ordering and scheduling puzzles. Give everything needed in the prompt. No answers.",
                  ["logic and deduction puzzles", "small Python functions", "tables and data given inline",
                   "scheduling and ordering", "spot the bug in a short snippet"]),
}


def words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def nebius(model: str, prompt: str, key: str) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 1.0, "max_tokens": 8000}
    req = urllib.request.Request(NEBIUS + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"] or ""
        except Exception:
            time.sleep(3 * (attempt + 1))
    return ""


def cmd_prompts(args) -> None:
    key = os.environ.get("NEBIUS_API_KEY")
    if not key:
        sys.exit("NEBIUS_API_KEY is not set (source ~/.nebius/token-factory.env)")
    held = [words(json.loads(l)["question"]) for l in open(GEN / "gsm8k" / "test.jsonl")]
    held += [words(json.loads(l)["prompt"]) for l in open(GEN / "ifeval" / "ifeval_input_data.jsonl")]
    seen = [words(json.loads(l)["prompt"]) for f in args.exclude for l in open(f)]
    n_old = len(seen)
    calls = [(kind, i, instr, topics[i % len(topics)]) for kind, (n, instr, topics) in KINDS.items()
             if kind in args.kinds for i in range(n)]

    def one(c):
        kind, i, instr, topic = c
        text = nebius(args.model, f"Write {args.per_call} different {instr} Theme for this batch: {topic}. "
                                  "Make them varied in wording and difficulty. Return only a JSON list of strings.", key)
        m = re.search(r"\[.*\]", text, re.S)
        try:
            return kind, topic, [" ".join(str(x).split()) for x in json.loads(m.group(0))] if m else []
        except ValueError:
            return kind, topic, []

    with ThreadPoolExecutor(6) as ex:
        results = list(ex.map(one, calls))
    rows, dropped_close, dropped_dup = [], 0, 0
    for kind, topic, prompts in results:
        for p in prompts:
            w = words(p)
            if len(p) < 25 or len(w) < 6:
                continue
            if any(jaccard(w, h) >= 0.5 for h in held):
                dropped_close += 1
                continue
            if any(jaccard(w, s) >= 0.7 for s in seen):
                dropped_dup += 1
                continue
            seen.append(w)
            rows.append({"kind": kind, "topic": topic, "prompt": p})
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(f"{len(rows)} prompts {dict(Counter(r['kind'] for r in rows))}; dropped {dropped_close} close to GSM8K/IFEval, "
          f"{dropped_dup} near-duplicates (of each other or of {n_old} earlier prompts); written by nebius-token-factory: {args.model} -> {args.out}")


# Ways a user asks for the final answer on a math question. None is the wording our own general check uses,
# so that check stays a test of unseen phrasing.
FORMATS = [
    "Give the final answer on the last line as: Answer: <number>",
    "End your reply with a line that reads 'Final answer: <number>'.",
    "Put the final number in \\boxed{} at the end.",
    "Finish with the result alone on the last line.",
    "State the final answer clearly at the end, in the form 'The answer is <number>.'",
    "Conclude with: Result = <number>",
    "Write the final answer on its own line, prefixed with '=> '.",
    "At the end, give just the number on a separate line.",
]


def cmd_answers(args) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    prompts = [json.loads(l) for l in open(args.prompts)]
    rng = random.Random(args.seed)
    if args.format_lines:
        for p in prompts:
            if p["kind"] == "math":
                p["prompt"] = p["prompt"] + rng.choice(["\n\n", "\n", " "]) + rng.choice(FORMATS)
    jobs = [(p, args.seed_base + i, rng.random() < args.think_share) for i, p in enumerate(prompts)]

    def generate(job):
        p, seed, thinking = job
        body = {"model": args.model, "messages": [{"role": "user", "content": p["prompt"]}], "temperature": 0.6,
                "top_p": 0.95, "max_tokens": 4096 if thinking else 2048, "seed": seed,
                "chat_template_kwargs": {"enable_thinking": thinking}}
        req = urllib.request.Request(args.base_url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                ch = json.loads(resp.read())["choices"][0]
        except Exception:
            return None
        if ch.get("finish_reason") != "stop" or not (ch["message"].get("content") or "").strip():
            return None
        content = ch["message"]["content"].strip()
        if not thinking and p["kind"] == "math" and len(content) < args.min_worked_chars:
            return None  # reasoning off and no working shown: the base model is usually wrong on these
        if thinking:
            reasoning = ch["message"].get("reasoning_content") or ch["message"].get("reasoning")
            if not reasoning:
                return None
            content = f"<think>\n{reasoning.strip()}\n</think>\n{content}"
        return {"messages": [{"role": "user", "content": p["prompt"]}, {"role": "assistant", "content": content}],
                "id": f"{args.id_prefix}/{seed}", "kind": p["kind"], "thinking": thinking}

    with ThreadPoolExecutor(48) as ex:
        rows = [r for r in ex.map(generate, jobs) if r]
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(f"{len(rows)} of {len(jobs)} rows kept {dict(Counter((r['kind'], r['thinking']) for r in rows))} -> {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--model", default="openai/gpt-oss-120b")
    p.add_argument("--per-call", type=int, default=40)
    p.add_argument("--kinds", nargs="+", default=list(KINDS))
    p.add_argument("--exclude", nargs="*", default=[], help="earlier prompt files; near-duplicates of them are dropped")
    p.add_argument("--out", required=True)
    a = sub.add_parser("answers")
    a.add_argument("--prompts", required=True)
    a.add_argument("--base-url", default="http://localhost:8011/v1")
    a.add_argument("--model", default="nano4b")
    a.add_argument("--think-share", type=float, default=0.4, help="share of rows answered with reasoning on")
    a.add_argument("--format-lines", action="store_true", help="append an answer-format request to math prompts")
    a.add_argument("--min-worked-chars", type=int, default=0,
                   help="reasoning-off math answers shorter than this are dropped (no working shown)")
    a.add_argument("--seed", type=int, default=0, help="seeds the reasoning on/off split and the format lines")
    a.add_argument("--seed-base", type=int, default=8_000_000, help="request seed of the first prompt")
    a.add_argument("--id-prefix", default="replay2")
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    cmd_prompts(args) if args.cmd == "prompts" else cmd_answers(args)


if __name__ == "__main__":
    main()
