"""Score Matbench probe replies against fold-0 targets.

    python3 -I score.py ROOT   (reads ROOT/prompts, ROOT/runs/<model>/*.jsonl; writes ROOT/runs/scores.json)

Unparseable replies count as wrong: a band gap of 0 (metal guess) for MAE, the wrong class for is_metal.
"""
import json
import re
import sys
from pathlib import Path

NUM = re.compile(r"-?\d+(?:\.\d+)?")


def parse_gap(s):
    if not s:
        return None
    m = NUM.findall(s)
    return max(0.0, float(m[-1])) if m else None


def parse_metal(s):
    if not s:
        return None
    t = s.strip().lower()
    t = re.sub(r"[^a-z\- ]", " ", t)
    if "non-metal" in t or "nonmetal" in t or "non metal" in t:
        return False
    if re.search(r"\bmetal\b", t):
        return True
    return None


def main(root):
    root = Path(root)
    base = json.loads((root / "prompts" / "baselines.json").read_text())
    tgt = {}
    for task in ("expt_gap", "expt_is_metal"):
        for line in open(root / "prompts" / f"{task}_fold0.jsonl"):
            x = json.loads(line)
            tgt[x["id"]] = x["target"]
    scores = {"baselines": base}
    for d in sorted(p for p in (root / "runs").iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.jsonl")):
            rows = [json.loads(l) for l in open(f) if l.strip()]
            task = "expt_gap" if f.name.startswith("expt_gap") else "expt_is_metal"
            ys = [tgt[r["id"]] for r in rows]
            if task == "expt_gap":
                preds = [parse_gap(r.get("content")) for r in rows]
                valid = sum(p is not None for p in preds)
                mae = sum(abs((p if p is not None else 0.0) - y) for p, y in zip(preds, ys)) / len(ys)
                s = {"n": len(ys), "valid": valid, "mae": round(mae, 4)}
            else:
                preds = [parse_metal(r.get("content")) for r in rows]
                valid = sum(p is not None for p in preds)
                preds = [(p if p is not None else (not y)) for p, y in zip(preds, ys)]
                pos = sum(ys); neg = len(ys) - pos
                tp = sum(p and y for p, y in zip(preds, ys)); tn = sum((not p) and (not y) for p, y in zip(preds, ys))
                s = {"n": len(ys), "valid": valid, "bacc": round(0.5 * (tp / pos + tn / neg), 4)}
            toks = [r["usage"]["completion_tokens"] for r in rows if r.get("usage")]
            s["mean_out_tokens"] = round(sum(toks) / max(1, len(toks)), 1)
            s["errors"] = sum("error" in r for r in rows)
            scores.setdefault(d.name, {})[f.stem] = s
    (root / "runs" / "scores.json").write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
