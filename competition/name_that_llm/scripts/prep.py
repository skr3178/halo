"""Name that LLM -> Halo SFT rows. Split by prompt (unseen prompts in dev, like the hidden test): 120 train / 30 dev.
    python3 -I scripts/prep.py <ntl_pilot dir>
Writes data/train_sft.jsonl, data/dev.jsonl (id, label, messages without the answer), data/split.json."""
import csv, json, random, sys
from pathlib import Path

root = Path(sys.argv[1])
csv.field_size_limit(10**7)
rows = list(csv.DictReader(open(root / "data/train.csv", newline="", encoding="utf-8")))
labels = sorted({r["model"] for r in rows})
prompts = sorted({r["prompt_id"] for r in rows})
random.Random(0).shuffle(prompts)
dev_p = set(prompts[:30])

SYSTEM = "You identify which AI model wrote a piece of text. Reply with the model name only."
OPTIONS = ", ".join(labels)


def msgs(text):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Text:\n{text}\n\nWhich model wrote this text? Options: {OPTIONS}.\nReply with exactly one option."}]


tr, dv = [], []
for r in rows:
    if r["prompt_id"] in dev_p:
        dv.append({"id": r["id"], "prompt_id": r["prompt_id"], "label": r["model"], "messages": msgs(r["text"])})
    else:
        tr.append({"messages": msgs(r["text"]) + [{"role": "assistant", "content": r["model"]}]})
random.Random(1).shuffle(tr)
(root / "data/train_sft.jsonl").write_text("".join(json.dumps(x) + "\n" for x in tr))
(root / "data/dev.jsonl").write_text("".join(json.dumps(x) + "\n" for x in dv))
(root / "data/split.json").write_text(json.dumps({"labels": labels, "dev_prompts": sorted(dev_p)}, indent=1))
print(f"train {len(tr)} rows, dev {len(dv)} rows, {len(labels)} labels")
