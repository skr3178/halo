"""Final Halo training file (v3): the band-gap task rows from build_v2.py --holdout plus general replay rows, i.e. the
untrained gpt-oss-20b's own final answers to general prompts (math, constrained writing, knowledge, reasoning), so the
fine-tune keeps what the base model could already do.

    python3 assemble_v3.py TASK_TRAIN.jsonl REPLAY_ANSWERS.jsonl TOKENIZER_DIR OUT.jsonl

Replay prompts: the main Halo entry's replay2 + replay3 prompt sets (written by an open model on Nebius Token Factory,
prompts close to a GSM8K test question or an IFEval prompt dropped). Answers: scripts/vm_eval.py --replay (base model,
harmony template, reasoning effort low, greedy). A replay row is kept when the answer finished, is not empty, fits in
the 1,024-token training length with the template, and (math prompts) shows working (>= 80 characters). Rows are
user + assistant only (no system turn), trained like the task rows: empty analysis channel, final answer.
"""
import hashlib
import json
import random
import sys
from pathlib import Path


def main(task_train, replay, tok_dir, out):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir)
    rows = [json.loads(line) for line in open(task_train)]
    n_task = len(rows)
    kept, why = [], {"error": 0, "unfinished": 0, "empty": 0, "short_math": 0, "too_long": 0}
    for r in (json.loads(line) for line in open(replay)):
        a = (r.get("answer") or "").strip()
        if "error" in r:
            why["error"] += 1
        elif r.get("finish") != "stop":
            why["unfinished"] += 1
        elif not a:
            why["empty"] += 1
        elif r.get("kind") == "math" and len(a) < 80:
            why["short_math"] += 1
        else:
            text = (f"<|start|>user<|message|>{r['prompt']}<|end|><|start|>assistant<|channel|>analysis<|message|>"
                    f"<|end|><|start|>assistant<|channel|>final<|message|>{a}<|return|>")
            if len(tok(text, add_special_tokens=False)["input_ids"]) > 1000:
                why["too_long"] += 1
            else:
                kept.append({"messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": a}]})
    rows += kept
    random.Random(0).shuffle(rows)
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    m = {"task_rows": n_task, "replay_rows": len(kept), "replay_dropped": why, "total": len(rows),
         "sha256": hashlib.sha256(Path(out).read_bytes()).hexdigest()}
    Path(out).with_suffix(".manifest.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(m))


if __name__ == "__main__":
    main(*sys.argv[1:5])
