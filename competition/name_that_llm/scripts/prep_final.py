"""Name that LLM, FINAL data (10 Dec 2026): lock a test set, build the final training files, check for overlap.
    uv run --quiet --with pandas --with pyarrow python -I scripts/prep_final.py <ntl_pilot dir> <open_pool dir>

Recipe frozen 9 Dec (stage 1 = official x2 + Open Pool, stage 2 = official only). The 30 dev prompts were used to pick
between runs, so the final score comes from a NEW locked test set:
  - test = 30 of the 120 former training prompts, random.Random(20261210), all 18 texts each (540 texts)
  - train = the other 120 official prompts (90 former train + the 30 former dev), plus the same Open Pool rows as
    before (same filters, same per-label sampling, seed 0; the pool filters do not depend on the split)
Writes data/final/ (refuses to overwrite an existing test_lock.json):
  test_lock.json       test prompt ids, sha256 of every test text, one lock hash over both
  clf_pool_final.jsonl stage-1 training rows; clf_official_final.jsonl stage-2 rows
  clf_test.jsonl       the 540 test texts (id, prompt_id, label, prompt) in the classifier format
  test_sft.jsonl       the same texts in the SFT/name-ranking format (untrained-model baseline, as data/dev.jsonl)
  tfidf_train.jsonl    official training texts + labels (TF-IDF baseline)
  overlap_check.json   test vs training: prompt ids, exact and normalised text matches, shared 13-word runs
  manifest.json        counts, filters, sources
"""
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd

CAP, OFFICIAL_REPEAT, SIM_MAX, SEED_TEST, NGRAM = 6700, 2, 0.25, 20261210, 13
SYSTEM = "Identify which AI model wrote the following text."  # classifier rows, as prep_clf.py
SFT_SYSTEM = "You identify which AI model wrote a piece of text. Reply with the model name only."  # as prep.py

root, pool_dir = Path(sys.argv[1]), Path(sys.argv[2])
out = root / "data/final"
out.mkdir(parents=True, exist_ok=True)
if (out / "test_lock.json").exists():
    sys.exit("test_lock.json exists: the test set is already locked; delete it only on purpose")

split = json.loads((root / "data/split.json").read_text())
labels, dev_p = split["labels"], set(split["dev_prompts"])
off = pd.read_csv(root / "data/train.csv")
assert sorted(off.model.unique()) == labels
former_train = sorted(set(off.prompt_id) - dev_p)
assert len(former_train) == 120
test_p = sorted(random.Random(SEED_TEST).sample(former_train, 30))
sha = lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest()

te = off[off.prompt_id.isin(test_p)].sort_values(["prompt_id", "model"])
tr = off[~off.prompt_id.isin(test_p)]
text_hashes = {i: sha(t) for i, t in zip(te.id, te.text)}
lock_body = json.dumps({"test_prompts": test_p, "text_sha256": text_hashes}, sort_keys=True)
lock = {"created_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "seed": SEED_TEST,
        "rule": "random.Random(seed).sample(sorted(120 former training prompts), 30)",
        "test_prompts": test_p, "n_texts": len(te), "text_sha256": text_hashes, "lock_sha256": sha(lock_body)}

row = lambda text, label, **x: {**x, "prompt": [{"role": "system", "content": SYSTEM},
                                                {"role": "user", "content": text}], "label": label}
official = [row(t, m) for t, m in zip(tr.text, tr.model)]
test = [row(t, m, id=i, prompt_id=p) for i, p, t, m in zip(te.id, te.prompt_id, te.text, te.model)]
opts = ", ".join(labels)
sft = [{"id": i, "prompt_id": p, "label": m, "messages": [
    {"role": "system", "content": SFT_SYSTEM},
    {"role": "user", "content": f"Text:\n{t}\n\nWhich model wrote this text? Options: {opts}.\nReply with exactly one option."}]}
    for i, p, t, m in zip(te.id, te.prompt_id, te.text, te.model)]

# Open Pool: identical filters and sampling to prep_clf.py (so stage 1 sees the same pool rows as the kept run).
pool = pd.read_parquet(pool_dir / "ntl_open_pool.parquet")
n0 = len(pool)
keep = (~pool.flag_near_train_prompt) & (~pool.flag_train_prompt_regen) & (pool.max_sim_train_prompt <= SIM_MAX) \
    & (~pool.flag_kb_proxy_after_ruling) & (~pool.flag_gemini37_routing_risk)
pool = pool[keep]
pool = pool[~pool.text.str.strip().isin(set(off.text.str.strip()))]
pool = pool[pool.model.isin(labels)]
n1 = len(pool)
pool = pd.concat([g.sample(min(len(g), CAP), random_state=0) for _, g in pool.groupby("model")])
pool_rows = [row(t, m) for t, m in zip(pool.text, pool.model)]

train = official * OFFICIAL_REPEAT + pool_rows
train = [train[i] for i in pd.Series(range(len(train))).sample(frac=1, random_state=1).tolist()]
off_shuf = [official[i] for i in pd.Series(range(len(official))).sample(frac=1, random_state=1).tolist()]

# Overlap check: every training text (official + pool) against every test text.
norm = lambda t: re.sub(r"\s+", " ", t).strip().lower()
words = lambda t: re.findall(r"\w+", t.lower())
train_texts = list(tr.text) + list(pool.text)
test_exact, test_norm = set(te.text.str.strip()), {norm(t): i for i, t in zip(te.id, te.text)}
grams = {}
for i, t in zip(te.id, te.text):
    w = words(t)
    for k in range(len(w) - NGRAM + 1):
        grams.setdefault(" ".join(w[k:k + NGRAM]), set()).add(i)
exact = sum(t.strip() in test_exact for t in train_texts)
normed = sum(norm(t) in test_norm for t in train_texts)
shared = {}
for j, t in enumerate(train_texts):
    w = words(t)
    hit = {i for k in range(len(w) - NGRAM + 1) for i in grams.get(" ".join(w[k:k + NGRAM]), ())}
    for i in hit:
        shared.setdefault(i, []).append("official" if j < len(tr) else "pool")
check = {
    "test_prompts_in_training": sorted(set(test_p) & set(tr.prompt_id)),
    "exact_text_matches": exact, "normalised_text_matches": normed,
    f"test_texts_sharing_a_{NGRAM}_word_run_with_training": len(shared),
    "sharing_detail": {i: {"official": v.count("official"), "pool": v.count("pool")} for i, v in sorted(shared.items())},
    "pool_filters": "rows the Open Pool flags as near ANY of the 150 official prompts are dropped (prep_clf.py)",
    "train_texts_checked": len(train_texts), "test_texts": len(te),
}

w = lambda name, rows: (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
(out / "test_lock.json").write_text(json.dumps(lock, indent=1))
w("clf_pool_final.jsonl", train)
w("clf_official_final.jsonl", off_shuf)
w("clf_test.jsonl", test)
w("test_sft.jsonl", sft)
w("tfidf_train.jsonl", [{"text": t, "label": m} for t, m in zip(tr.text, tr.model)])
(out / "overlap_check.json").write_text(json.dumps(check, indent=1))
manifest = {
    "pool": "crtproduction/name-that-llm-open-pool (Kaggle, v20, CC BY-SA 4.0)",
    "pool_rows_total": n0, "pool_rows_after_filters": n1, "pool_rows_used": len(pool_rows),
    "official_train_prompts": int(tr.prompt_id.nunique()), "official_rows": len(official),
    "official_repeat": OFFICIAL_REPEAT, "stage1_rows": len(train), "stage2_rows": len(off_shuf), "test_rows": len(test),
    "test_lock_sha256": lock["lock_sha256"],
    "sources": pool.groupby(["source_dataset", "source_license"]).size().sort_values(ascending=False)
                   .reset_index().rename(columns={0: "rows"}).to_dict("records"),
}
(out / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps({k: v for k, v in manifest.items() if k != "sources"}, indent=1))
print(json.dumps({k: v for k, v in check.items() if k != "sharing_detail"}, indent=1))
print("lock", lock["lock_sha256"], "test prompts", test_p)
