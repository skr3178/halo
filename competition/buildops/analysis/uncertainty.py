"""Uncertainty for one or more eval runs (the rows.jsonl that eval_plans.py / judge_eval.py write).

    python buildops/analysis/uncertainty.py RUN_DIR [RUN_DIR ...] [--vs BASE_DIR] [--resamples 10000] [--json OUT]

Per run:
- mean savings (the headline, as judge_eval.py reports it) and the penalised mean (unsafe day = -100%), each with a
  95% bootstrap CI that resamples BUILDINGS (all of a building's days move together, since days of one building are
  not independent);
- unsafe rate with a 95% Wilson CI (days treated as independent; the building-clustered CI is given too);
- days improved / worse / same vs the default plan (|savings| <= 0.5 pt counts as same).
With --vs, each run is also paired with BASE_DIR on the items both have: the mean difference in savings (headline and
penalised) with a building-clustered paired bootstrap CI, and an exact McNemar test on the unsafe flags.
Seeds: the bootstrap uses a fixed RNG seed (0), so reruns give the same numbers. Nothing here varies the model's
sampling seed; that spread comes from running the eval with seeds 0-2.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

SAME = 0.005


def load(run: str) -> dict[str, dict]:
    rows = {}
    for line in open(Path(run) / "rows.jsonl"):
        r = json.loads(line)
        parts = r["id"].split("/")
        r["_building"] = "/".join(parts[:2])  # split/building
        r["_pen"] = -1.0 if r["unsafe"] else r["savings"]
        rows[r["id"]] = r
    return rows


def clusters(ids: list[str], rows: dict) -> list[np.ndarray]:
    by = defaultdict(list)
    for i, k in enumerate(ids):
        by[rows[k]["_building"]].append(i)
    return [np.array(v) for v in by.values()]


def cluster_boot(values: np.ndarray, groups: list[np.ndarray], n: int, rng) -> tuple[float, float]:
    """95% percentile CI of the mean over days, resampling whole buildings."""
    sums = np.array([values[g].sum() for g in groups])
    sizes = np.array([len(g) for g in groups])
    pick = rng.integers(0, len(groups), size=(n, len(groups)))
    means = sums[pick].sum(1) / sizes[pick].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def describe(run: str, rows: dict, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ids = sorted(rows)
    g = clusters(ids, rows)
    sav = np.array([rows[k]["savings"] for k in ids])
    pen = np.array([rows[k]["_pen"] for k in ids])
    uns = np.array([float(rows[k]["unsafe"]) for k in ids])
    k = int(uns.sum())
    return {
        "run": run, "n": len(ids), "buildings": len(g),
        "mean_savings": float(sav.mean()), "mean_savings_ci": cluster_boot(sav, g, n, rng),
        "penalised": float(pen.mean()), "penalised_ci": cluster_boot(pen, g, n, rng),
        "unsafe": k, "unsafe_rate": k / len(ids), "unsafe_wilson": wilson(k, len(ids)),
        "unsafe_cluster_ci": cluster_boot(uns, g, n, rng),
        "improved": int((sav > SAME).sum()), "worse": int((sav < -SAME).sum()),
        "same": int((np.abs(sav) <= SAME).sum()),
    }


def paired(run: str, rows: dict, base_run: str, base: dict, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ids = sorted(set(rows) & set(base))
    g = clusters(ids, rows)
    out = {"run": run, "vs": base_run, "n": len(ids)}
    for key, field in (("diff_savings", "savings"), ("diff_penalised", "_pen")):
        d = np.array([rows[k][field] - base[k][field] for k in ids])
        out[key] = float(d.mean())
        out[key + "_ci"] = cluster_boot(d, g, n, rng)
    b = sum(1 for k in ids if rows[k]["unsafe"] and not base[k]["unsafe"])
    c = sum(1 for k in ids if base[k]["unsafe"] and not rows[k]["unsafe"])
    out.update({"unsafe_only_run": b, "unsafe_only_base": c, "mcnemar_p": mcnemar_exact(b, c)})
    return out


def pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--vs", default=None)
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    base = load(args.vs) if args.vs else None
    res = {"runs": [], "paired": []}
    print("| Run | Days (bldgs) | Mean savings [95% CI] | Unsafe = -100% [95% CI] | Unsafe [Wilson 95%] | Better / worse / same |")
    print("|---|---|---|---|---|---|")
    for run in args.runs:
        rows = load(run)
        d = describe(run, rows, args.resamples, args.seed)
        res["runs"].append(d)
        lo, hi = d["mean_savings_ci"]
        plo, phi = d["penalised_ci"]
        wlo, whi = d["unsafe_wilson"]
        print(f"| {Path(run).name} | {d['n']} ({d['buildings']}) | {pct(d['mean_savings'])} [{pct(lo)}, {pct(hi)}] | "
              f"{pct(d['penalised'])} [{pct(plo)}, {pct(phi)}] | {100 * d['unsafe_rate']:.1f}% [{100 * wlo:.1f}, "
              f"{100 * whi:.1f}] | {d['improved']} / {d['worse']} / {d['same']} |")
    if base:
        print()
        print(f"Paired vs {Path(args.vs).name} (same items; CI resamples buildings):")
        print()
        print("| Run | Days | Diff mean savings [95% CI] | Diff with unsafe = -100% [95% CI] | Unsafe only in run / only in base | McNemar p |")
        print("|---|---|---|---|---|---|")
        for run in args.runs:
            if Path(run).resolve() == Path(args.vs).resolve():
                continue
            p = paired(run, load(run), args.vs, base, args.resamples, args.seed)
            res["paired"].append(p)
            lo, hi = p["diff_savings_ci"]
            plo, phi = p["diff_penalised_ci"]
            print(f"| {Path(run).name} | {p['n']} | {100 * p['diff_savings']:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
                  f"{100 * p['diff_penalised']:+.1f} pts [{100 * plo:+.1f}, {100 * phi:+.1f}] | "
                  f"{p['unsafe_only_run']} / {p['unsafe_only_base']} | {p['mcnemar_p']:.3g} |")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
