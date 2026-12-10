"""Untrained vs fine-tuned on the same split-0 formula-only prompts, all four tasks, with paired bootstrap ranges.

    .venv-matbench/bin/python scripts/compare_base_ft.py
"""
import json
import math
import re

import numpy as np
from sklearn.metrics import roc_auc_score

NUM = re.compile(r"-?\d+(?:\.\d+)?")
FT = {"expt_gap": "nohint_e2p", "expt_is_metal": "nohint_e2p", "glass": "extra_fold0", "steels": "extra_fold0"}
POS = {"expt_is_metal": ("metal", "non"), "glass": ("yes", "no")}
BASES = [("base_mt_f0", "untrained, answers directly"), ("base_reason_f0", "untrained, reasons first (low)")]


def load(tag, task):
    return {r["id"]: r for r in map(json.loads, open(f"runs/sft_eval/{tag}/test_{task}.jsonl"))}


def number(r):
    m = NUM.findall(r.get("content") or "")
    return max(0.0, float(m[-1])) if m else 0.0


def prob(r, task):
    pos, neg = POS[task]
    t = r.get("first_top_logprobs")
    if t:
        a = sum(math.exp(v) for k, v in t.items() if k.strip().lower().startswith(pos))
        b = sum(math.exp(v) for k, v in t.items() if k.strip().lower().startswith(neg))
        if a + b > 0:
            return a / (a + b)
    words = re.findall(r"[a-z\-]+", (r.get("content") or "").lower())
    if task == "expt_is_metal":
        return 0.0 if any(w in ("non-metal", "nonmetal") or w.startswith("non") for w in words) else (1.0 if "metal" in words else 0.5)
    return 1.0 if "yes" in words else (0.0 if "no" in words else 0.5)


def bacc(y, p):
    y, h = np.asarray(y, bool), np.asarray(p) > 0.5
    return 0.5 * ((h & y).sum() / y.sum() + (~h & ~y).sum() / (~y).sum())


rng = np.random.default_rng(0)
out = []
for task in ("expt_gap", "expt_is_metal", "glass", "steels"):
    tgt = {r["id"]: r["target"] for r in map(json.loads, open(f"sft_base_cmp_fold0/test_{task}.jsonl"))}
    ids = sorted(tgt)
    ft = load(FT[task], task)
    y = np.array([float(tgt[i]) for i in ids])
    for tag, label in BASES:
        b = load(tag, task)
        if task in POS:
            pf = np.array([prob(ft[i], task) for i in ids]); pb = np.array([prob(b[i], task) for i in ids])
            f_m, b_m = bacc(y, pf), bacc(y, pb)
            diffs = []
            for _ in range(2000):
                k = rng.integers(0, len(ids), len(ids))
                diffs.append(bacc(y[k], pf[k]) - bacc(y[k], pb[k]))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            row = {"task": task, "vs": label, "metric": "balanced accuracy", "untrained": round(b_m, 4), "fine_tuned": round(f_m, 4),
                   "change": f"{f_m - b_m:+.3f} [{lo:+.3f}, {hi:+.3f}]", "errors_fewer_pct": round(100 * ((1 - b_m) - (1 - f_m)) / (1 - b_m), 1)}
            if tag == "base_mt_f0":
                row["rocauc"] = f"{roc_auc_score(y.astype(bool), pb):.4f} -> {roc_auc_score(y.astype(bool), pf):.4f}"
        else:
            ef = np.abs(np.array([number(ft[i]) for i in ids]) - y); eb = np.abs(np.array([number(b[i]) for i in ids]) - y)
            d = ef - eb
            boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            row = {"task": task, "vs": label, "metric": "MAE", "untrained": round(eb.mean(), 4), "fine_tuned": round(ef.mean(), 4),
                   "change": f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", "lower_error_pct": round(100 * (eb.mean() - ef.mean()) / eb.mean(), 1)}
        out.append(row)
        print(json.dumps(row))
json.dump(out, open("runs/base_vs_ft_fold0.json", "w"), indent=1)
