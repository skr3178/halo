"""Score runs/sft_eval/<tag>/*.jsonl against the targets in sft_*/ (fresh_expt_gap included). Unparseable = wrong (gap 0 / wrong class).

    python3 -I score_sft.py ROOT
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from score import parse_gap, parse_metal  # noqa: E402



def p_metal(r):
    """P(answer starts with 'metal') from the first token's top log-probs; None if not recorded."""
    import math
    t = r.get("first_top_logprobs")
    if not t:
        return None
    m = sum(math.exp(v) for k, v in t.items() if k.strip().lower().startswith("metal"))
    n = sum(math.exp(v) for k, v in t.items() if k.strip().lower().startswith("non"))
    return m / (m + n) if m + n > 0 else 0.5


root = Path(sys.argv[1])
tgt = {}
for f in sorted(root.glob("sft_*/*_expt_*.jsonl")):  # ids are shared across prompt dirs with identical targets
    for l in open(f):
        x = json.loads(l); tgt[x["id"]] = x["target"]
out = {}
for d in sorted((root / "runs/sft_eval").iterdir()):
    if not d.is_dir():
        continue
    for f in sorted(d.glob("*expt_*.jsonl")):  # band gap / metal only; glass + steels: scripts/score_extra.py
        rows = [json.loads(l) for l in open(f) if l.strip()]
        ys = [tgt[r["id"]] for r in rows]
        if "gap" in f.stem:
            ps = [parse_gap(r.get("content")) for r in rows]
            s = {"n": len(rows), "valid": sum(p is not None for p in ps),
                 "mae": round(sum(abs((p if p is not None else 0) - y) for p, y in zip(ps, ys)) / len(ys), 4)}
        else:
            ps = [parse_metal(r.get("content")) for r in rows]
            v = sum(p is not None for p in ps)
            ps = [p if p is not None else (not y) for p, y in zip(ps, ys)]
            pos = sum(ys); neg = len(ys) - pos
            s = {"n": len(rows), "valid": v, "bacc": round(0.5 * (sum(p and y for p, y in zip(ps, ys)) / pos
                                                                   + sum((not p) and (not y) for p, y in zip(ps, ys)) / neg), 4)}
            pm = [p_metal(r) for r in rows]
            if all(x is not None for x in pm):  # ROC AUC from P(metal), as Matbench computes it
                order = sorted(range(len(ys)), key=lambda j: pm[j])
                ranks = [0.0] * len(ys)
                i = 0
                while i < len(order):
                    k = i
                    while k + 1 < len(order) and pm[order[k + 1]] == pm[order[i]]:
                        k += 1
                    for j in range(i, k + 1):
                        ranks[order[j]] = (i + k) / 2 + 1
                    i = k + 1
                s["rocauc"] = round((sum(r for r, y in zip(ranks, ys) if y) - pos * (pos + 1) / 2) / (pos * neg), 4)
        out.setdefault(d.name, {})[f.stem] = s
(root / "runs/sft_eval/scores.json").write_text(json.dumps(out, indent=2))
for tag, v in out.items():
    print(tag, {k: (s.get("mae", s.get("bacc")), s["valid"]) for k, s in v.items()})
