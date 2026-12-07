"""Build the SFT dataset: one chat per train item, answered with the teacher's best plan.

    cd <starter kit> && .venv/bin/python /media/skr/storage/kaggle/halo/buildops/build_sft.py --out <file.jsonl>

Rows are {"messages": [system, user, assistant]} for Halo's `conversation_field: messages`. The assistant turn is
the plan as one JSON object, keys in plan_space order. With reasoning off, the chat template renders it as
"<think></think>{...}", which is what the model sees at inference with enable_thinking=False.
Only the train split goes in: dev picks checkpoints, test and fresh are never trained on.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from plan_space import KNOBS  # noqa: E402


def plan_text(plan: dict) -> str:
    return json.dumps({k: plan[k] for k in KNOBS})


def reword(it: dict, bank: dict) -> dict:
    """Train rows only: swap the note's wording for a paraphrase (70%), same meaning and overrides."""
    rng = random.Random("reword:" + it["id"])
    kind = it["note"]["type"]
    if rng.random() >= 0.7 or not bank.get(kind):
        return it
    occ = it["facts"]["occupants_per_room"]
    text = rng.choice(bank[kind]).format(n=max(1, occ // 2), usual=occ)
    return {**it, "note": {**it["note"], "text": text, "paraphrased": True}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["train"])
    ap.add_argument("--extra", nargs="*", default=[], help="other chat JSONL files to mix in (general replay rows)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher", default=str(task.DATA / "teacher.jsonl"))
    ap.add_argument("--paraphrases", default="", help="note_paraphrases.json: re-word train notes (70%% of them)")
    args = ap.parse_args()
    assert not {"test", "fresh"} & set(args.splits), "test and fresh items are never trained on"
    items = {json.loads(l)["id"]: json.loads(l) for l in open(task.DATA / "items.jsonl")}
    bank = json.load(open(args.paraphrases))["paraphrases"] if args.paraphrases else None
    rows = []
    for line in open(args.teacher):
        t = json.loads(line)
        if t["split"] in args.splits:
            it = items[t["id"]]
            if bank and it.get("note"):
                it = reword(it, bank)
            rows.append({"messages": task.messages(it) +
                         [{"role": "assistant", "content": plan_text(t["best_plan"])}], "id": t["id"]})
    n_task = len(rows)
    for path in args.extra:
        rows += [json.loads(l) for l in open(path)]
    random.Random(args.seed).shuffle(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:  # messages only: other columns would reach the collator
        for r in rows:
            f.write(json.dumps({"messages": r["messages"]}) + "\n")
    with open(str(args.out) + ".ids", "w") as f:
        f.write("\n".join(r.get("id", "") for r in rows) + "\n")
    print(f"{len(rows)} rows ({n_task} task rows, {len(rows) - n_task} extra) -> {args.out}")


if __name__ == "__main__":
    main()
