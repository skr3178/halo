"""Name that LLM -> Halo classification rows (9 Dec 2026). Same 120 train / 30 dev prompt split as prep.py (split.json).
    uv run --with pandas --with pyarrow python -I scripts/prep_clf.py <ntl_pilot dir> <open_pool dir>

Each row: {"prompt": [system, user=text], "label": model}. A short fixed system message replaces Ministral's default
one (long, and it embeds today's date). Writes:
  data/clf_official.jsonl  official train texts of the 120 train prompts (2,159)
  data/clf_pool.jsonl      the same + Open Pool sample (crtproduction/name-that-llm-open-pool v20, CC BY-SA 4.0)
  data/clf_dev.jsonl       the 540 dev texts (id, prompt_id, label, prompt)
  data/clf_pool_manifest.json  filters, counts and source attribution of the pool rows used
Pool filters: drop rows the pool flags as near an official training prompt (any of the 150, so dev prompts too),
rows with max_sim_train_prompt > 0.25, rows still flagged as Kaggle-proxy after the pool's ruling; then at most
CAP rows per label, uniformly at random (seed 0). Official rows are repeated OFFICIAL_REPEAT times.
"""
import json
import sys
from pathlib import Path

import pandas as pd

CAP = 6700
OFFICIAL_REPEAT = 2
SIM_MAX = 0.25
SYSTEM = "Identify which AI model wrote the following text."

root, pool_dir = Path(sys.argv[1]), Path(sys.argv[2])
split = json.loads((root / "data/split.json").read_text())
dev_p = set(split["dev_prompts"])
labels = split["labels"]
off = pd.read_csv(root / "data/train.csv")
assert sorted(off.model.unique()) == labels


def row(text, label, **extra):
    return {**extra, "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], "label": label}


tr = off[~off.prompt_id.isin(dev_p)]
dv = off[off.prompt_id.isin(dev_p)]
official = [row(t, m) for t, m in zip(tr.text, tr.model)]
dev = [row(t, m, id=i, prompt_id=p) for i, p, t, m in zip(dv.id, dv.prompt_id, dv.text, dv.model)]

pool = pd.read_parquet(pool_dir / "ntl_open_pool.parquet")
n0 = len(pool)
keep = (~pool.flag_near_train_prompt) & (~pool.flag_train_prompt_regen) & (pool.max_sim_train_prompt <= SIM_MAX) \
    & (~pool.flag_kb_proxy_after_ruling) & (~pool.flag_gemini37_routing_risk)
pool = pool[keep]
off_texts = set(off.text.str.strip())
pool = pool[~pool.text.str.strip().isin(off_texts)]
pool = pool[pool.model.isin(labels)]
n1 = len(pool)
pool = pd.concat([g.sample(min(len(g), CAP), random_state=0) for _, g in pool.groupby("model")])
pool_rows = [row(t, m) for t, m in zip(pool.text, pool.model)]

train = official * OFFICIAL_REPEAT + pool_rows
rng = pd.Series(range(len(train))).sample(frac=1, random_state=1).tolist()
train = [train[i] for i in rng]
off_shuf = [official[i] for i in pd.Series(range(len(official))).sample(frac=1, random_state=1).tolist()]

w = lambda name, rows: (root / "data" / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
w("clf_official.jsonl", off_shuf)
w("clf_pool.jsonl", train)
w("clf_dev.jsonl", dev)
manifest = {
    "pool": "crtproduction/name-that-llm-open-pool (Kaggle, v20, CC BY-SA 4.0)",
    "filters": {"flag_near_train_prompt": False, "flag_train_prompt_regen": False, "max_sim_train_prompt_max": SIM_MAX,
                "flag_kb_proxy_after_ruling": False, "flag_gemini37_routing_risk": False,
                "exact_official_text_removed": True, "cap_per_label": CAP, "seed": 0},
    "pool_rows_total": n0, "pool_rows_after_filters": n1, "pool_rows_used": len(pool_rows),
    "official_rows": len(official), "official_repeat": OFFICIAL_REPEAT, "train_rows": len(train), "dev_rows": len(dev),
    "per_label": pool.model.value_counts().sort_index().to_dict(),
    "sources": pool.groupby(["source_dataset", "source_license"]).size().sort_values(ascending=False)
                   .reset_index().rename(columns={0: "rows"}).to_dict("records"),
    "max_sim_train_prompt_used": {"mean": round(float(pool.max_sim_train_prompt.mean()), 4),
                                  "max": round(float(pool.max_sim_train_prompt.max()), 4)},
}
(root / "data/clf_pool_manifest.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps({k: v for k, v in manifest.items() if k not in ("sources", "per_label")}, indent=1))
print("per label:", manifest["per_label"])
