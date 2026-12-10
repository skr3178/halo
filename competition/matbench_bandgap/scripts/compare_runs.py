"""Compare scored runs against a baseline with paired bootstraps (2,000 resamples, seed 0).

    python3 -I compare_runs.py ROOT BASELINE TAG [TAG ...]
Reads runs/sft_eval/scores.json and the reply files; targets from sft_*/. Band gap: MAE difference (negative =
better than baseline). Metal: balanced-accuracy difference (positive = better). 95% percentile intervals.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score import parse_gap, parse_metal  # noqa: E402

root = Path(sys.argv[1]); base = sys.argv[2]; tags = sys.argv[3:]
d = json.load(open(root / "runs/sft_eval/scores.json"))
tgt = {}
for f in root.glob("sft_*/*_expt_*.jsonl"):
    for l in open(f):
        x = json.loads(l); tgt[x["id"]] = x["target"]


def rep(tag, name):
    p = root / f"runs/sft_eval/{tag}/{name}.jsonl"
    return {json.loads(l)["id"]: json.loads(l) for l in open(p)} if p.exists() else None


R = random.Random(0)


def boot_gap(a, b, name):
    A, B = rep(a, name), rep(b, name)
    if not A or not B:
        return "-"
    ids = sorted(A)
    e = lambda r, i: abs((parse_gap(r[i].get("content")) or 0) - tgt[i])  # noqa: E731
    dd = [e(B, i) - e(A, i) for i in ids]; n = len(dd)
    bs = sorted(sum(dd[R.randrange(n)] for _ in range(n)) / n for _ in range(2000))
    return f"{sum(dd)/n:+.3f} [{bs[50]:+.3f}, {bs[1949]:+.3f}]"


def boot_metal(a, b, name):
    A, B = rep(a, name), rep(b, name)
    if not A or not B:
        return "-"
    ids = sorted(A); ys = [bool(tgt[i]) for i in ids]

    def pr(r, i, y):
        p = parse_metal(r[i].get("content")); return (not y) if p is None else p
    pa = [pr(A, i, y) for i, y in zip(ids, ys)]; pb = [pr(B, i, y) for i, y in zip(ids, ys)]

    def ba(S, p):
        pos = [j for j in S if ys[j]]; neg = [j for j in S if not ys[j]]
        return 0.5 * (sum(p[j] for j in pos) / len(pos) + sum(not p[j] for j in neg) / len(neg))
    n = len(ids)
    bs = sorted(ba(s, pb) - ba(s, pa) for s in ([R.randrange(n) for _ in range(n)] for _ in range(2000)))
    return f"{ba(range(n), pb) - ba(range(n), pa):+.3f} [{bs[50]:+.3f}, {bs[1949]:+.3f}]"


def g(t, k, m):
    v = d.get(t, {}).get(k, {}).get(m)
    return f"{v:.3f}" if v is not None else "-"


print("| Model | Val gap (eV) | Test gap (eV) | Val metal | Test metal | Test metal ROC AUC |\n|---|---|---|---|---|---|")
for t in [base] + tags:
    print(f"| {t} | {g(t,'val_expt_gap','mae')} | {g(t,'test_expt_gap','mae')} | {g(t,'val_expt_is_metal','bacc')} | "
          f"{g(t,'test_expt_is_metal','bacc')} | {g(t,'test_expt_is_metal','rocauc')} |")
print(f"\n| vs {base} | Gap val | Gap test | Metal val | Metal test |\n|---|---|---|---|---|")
for t in tags:
    print(f"| {t} | {boot_gap(base, t, 'val_expt_gap')} | {boot_gap(base, t, 'test_expt_gap')} | "
          f"{boot_metal(base, t, 'val_expt_is_metal')} | {boot_metal(base, t, 'test_expt_is_metal')} |")
