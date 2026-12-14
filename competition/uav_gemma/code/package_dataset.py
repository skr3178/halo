"""Package the public training dataset (10 Dec 2026): the exact SFT rows of one training run, plus provenance.

    python3 package_dataset.py --runs_dir runs_dl/runs --train_meta <run>/train_meta.jsonl --out <dir>

1. build_sft.py over the teacher runs (passing episodes only, shortest per task), as in the training job.
2. Keep the rows whose tag is in the training run's train_meta.jsonl (rows that fit the token limit), in that order.
3. Scan for anything that looks like a credential; refuse to write if found.
Writes <out>/data/train.jsonl, <out>/data/all_passing.jsonl (every passing episode, incl. ones too long to train on),
<out>/sessions/*.json (the generated simulator sessions the episodes ran in) and <out>/stats.json.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

SECRET = re.compile(r"(hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|Bearer\s+[A-Za-z0-9._-]{20,}|AKIA[0-9A-Z]{16}|"
                    r"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--runs", default="batch1,batch2a,batch2b,batch2c")
    ap.add_argument("--train_meta", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    allp = out / "data" / "all_passing.jsonl"
    here = Path(__file__).parent
    subprocess.run([sys.executable, str(here / "build_sft.py"), "--runs",
                    *[str(Path(a.runs_dir) / r) for r in a.runs.split(",")], "--out", str(allp),
                    "--max_chars", "2000000"], check=True)
    rows = [json.loads(x) for x in open(allp)]
    by_tag = {r["meta"]["tag"]: r for r in rows}
    meta = [json.loads(x) for x in open(a.train_meta)]
    missing = [m["tag"] for m in meta if m["tag"] not in by_tag]
    if missing:
        sys.exit(f"{len(missing)} training rows not rebuilt, e.g. {missing[:3]}")
    train = []
    for m in meta:
        r = by_tag[m["tag"]]
        r["meta"]["tokens"] = m.get("tokens")
        train.append(r)
    for f, rs in (("train.jsonl", train), ("all_passing.jsonl", rows)):
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rs)
        hit = SECRET.search(text)
        if hit:
            sys.exit(f"possible credential in {f}: {hit.group(0)[:12]}...")
        (out / "data" / f).write_text(text + "\n")
    used = {r["meta"]["session"] for r in rows}
    (out / "sessions").mkdir(exist_ok=True)
    for f in Path(a.runs_dir).glob("*/sessions/*.json"):
        if f.name in used:
            shutil.copy(f, out / "sessions" / f.name)
    stats = {"train_rows": len(train), "all_passing": len(rows),
             "train_by_teacher": Counter(r["meta"]["teacher"] for r in train),
             "train_by_difficulty": Counter(r["meta"]["difficulty"] for r in train),
             "train_by_tier": Counter(r["meta"].get("tier") for r in train),
             "train_tokens_total": sum(m.get("tokens") or 0 for m in meta),
             "sessions": len(list((out / "sessions").glob("*.json")))}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
