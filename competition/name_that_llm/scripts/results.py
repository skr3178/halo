"""Build RESULTS.md: raw vs short fine-tune, every model, same split (540 dev texts, 30 unseen prompts).
    uv run --with numpy --with scipy --with scikit-learn python -I scripts/results.py <ntl_pilot dir>"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score

root = Path(sys.argv[1])
company = lambda s: s.split("-")[0].rstrip("0123456789.")
NAMES = {"qwen3_4b": ("Qwen3-4B-Instruct-2507", "ft-hf"), "ministral3_8b": ("Ministral 3 8B", "ft-mistral"),
         "gemma4_e4b": ("Gemma 4 E4B", "ft-gemma"), "gemma4_26b": ("Gemma 4 26B-A4B", "ft-gemma"),
         # Brev run, 9 Dec (H100 PCIe): same split, LoRA r16, LR 2e-4
         "ministral3_8b_5ep": ("Ministral 3 8B, 5 epochs", "ft-mistral"),
         "ministral3_14b": ("Ministral 3 14B Instruct", "ft-mistral"),
         "ministral3_8b_base": ("Ministral 3 8B Base (+ Instruct chat template)", "ft-mistral"),
         # Classifier pilot, 9 Dec (Modal B200): Halo classification, LoRA r16 + score head, text-only 8B Instruct
         "clf_ministral3_8b_official": ("Ministral 3 8B CLASSIFIER, official texts only", "ft-mistral"),
         "clf_ministral3_8b_pool": ("Ministral 3 8B CLASSIFIER, + 118,577 Open Pool texts", "ft-mistral"),
         "clf_ministral3_8b_stage2": ("Ministral 3 8B CLASSIFIER, pool run + stage 2 on official texts (2 ep, LR 5e-5)", "ft-mistral")}


def metrics(y, p):
    y, p = list(y), list(p)
    return (sum(a == b for a, b in zip(y, p)) / len(y), f1_score(y, p, average="macro"),
            sum(company(a) == company(b) for a, b in zip(y, p)) / len(y))


def rank_scores(path):
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    labels = np.array(d["labels"])
    rows = d["rows"]
    y = [r["label"] for r in rows]
    S = np.array([r["scores"] for r in rows])
    plain = metrics(y, labels[S.argmax(1)])
    # one label per model within each prompt (each dev prompt has all 18 models once)
    pred = np.empty(len(rows), dtype=object)
    by_p = {}
    for i, r in enumerate(rows):
        by_p.setdefault(r["prompt_id"], []).append(i)
    for idx in by_p.values():
        a, b = linear_sum_assignment(-S[idx])
        for i, j in zip(a, b):
            pred[idx[i]] = labels[j]
    return plain, metrics(y, pred)


def fmt(m):
    return "—" if m is None else f"{m[0]:.3f} / {m[1]:.3f} / {m[2]:.3f}"


lines = ["| Model (track) | Raw: probe, fixed setting | Raw: probe, best setting | Raw: rank 18 names | "
         "Fine-tuned: rank 18 names | Fine-tuned: rank + one per model per prompt |", "|---|---|---|---|---|---|"]
for key, (name, track) in NAMES.items():
    pf = root / "runs/probe" / f"{key}.json"
    probe_fixed = probe_best = None
    if pf.exists():
        sc = json.loads(pf.read_text())["scores"]
        s = sc["all_layers"]["C=0.1"]
        probe_fixed = (s["acc"], s["macro_f1"], s["company_acc"])
        b = max((v for layer in sc.values() for v in layer.values()), key=lambda v: v["acc"])
        probe_best = (b["acc"], b["macro_f1"], b["company_acc"])
    raw = rank_scores(root / "runs/rank" / f"{key}_raw.json")
    ft = rank_scores(root / "runs/rank" / f"{key}_ft.json")
    lines.append(f"| {name} ({track}) | {fmt(probe_fixed)} | {fmt(probe_best)} | {fmt(raw[0] if raw else None)} | "
                 f"{fmt(ft[0] if ft else None)} | {fmt(ft[1] if ft else None)} |")
print("\n".join(lines))
