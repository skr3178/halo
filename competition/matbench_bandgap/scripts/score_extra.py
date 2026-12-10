"""Score glass (P(yes) -> ROC AUC; balanced accuracy at 0.5) and steels (MAE in MPa) replies.

    .venv-matbench/bin/python scripts/score_extra.py runs/sft_eval/extra_fold0 sft_extra_fold0
"""
import json
import math
import re
import sys
from pathlib import Path

from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, roc_auc_score

NUM = re.compile(r"-?\d+(?:\.\d+)?")


def text_yes(r):
    """1 / 0 from the reply text ("yes" / "no"), None if neither (reasoning-mode replies carry no first-token log-probs)."""
    t = re.findall(r"\b(yes|no)\b", (r.get("content") or "").lower())
    return None if not t else float(t[-1] == "yes")


def p_yes(r):
    t = r.get("first_top_logprobs") or {}
    y = sum(math.exp(v) for k, v in t.items() if k.strip().lower().startswith("yes"))
    n = sum(math.exp(v) for k, v in t.items() if k.strip().lower().startswith("no"))
    if y + n > 0:
        return y / (y + n)
    h = text_yes(r)
    return 0.5 if h is None else h  # hard label: ROC AUC then equals balanced accuracy


def main(rep, prompts):
    rep, prompts = Path(rep), Path(prompts)
    out = {}
    tgt = {t: {(r := json.loads(l))["id"]: r["target"] for l in open(prompts / f"test_{t}.jsonl")} for t in ("glass", "steels")}
    rows = [json.loads(l) for l in open(rep / "test_glass.jsonl")]
    y = [bool(tgt["glass"][r["id"]]) for r in rows]
    p = [p_yes(r) for r in rows]
    out["glass"] = {"n": len(rows), "no_logprobs": sum(not r.get("first_top_logprobs") for r in rows),
                    "unparsed": sum(text_yes(r) is None and not r.get("first_top_logprobs") for r in rows),
                    "rocauc": round(roc_auc_score(y, p), 4),
                    "bacc_at_0.5": round(balanced_accuracy_score(y, [q > 0.5 for q in p]), 4),
                    "positive_rate": round(sum(y) / len(y), 3)}
    rows = [json.loads(l) for l in open(rep / "test_steels.jsonl")]
    pred, bad = [], 0
    for r in rows:
        m = NUM.findall(r.get("content") or "")
        bad += not m
        pred.append(float(m[-1]) if m else 0.0)
    true = [tgt["steels"][r["id"]] for r in rows]
    out["steels"] = {"n": len(rows), "unparsed": bad, "mae": round(mean_absolute_error(true, pred), 2)}
    print(json.dumps(out, indent=1))
    (rep / "extra_scores.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
