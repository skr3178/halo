"""Build SMPO/DPO preference pairs from the refinement simulations (no new simulations).

    python3 buildops/build_pairs.py --scored buildops/runs/refine{1,2,3,4}_scored.jsonl \
        --paraphrases scratch/buildops_data/note_paraphrases.json --out scratch/buildops_data/sft/pairs_v1.jsonl

Every refinement round simulated, per train day, the anchor (sample 0: the smoother's plan, i.e. what the student is
trained to imitate) and 12 perturbations of it. Per day and round, at most one pair:
  - anchor unsafe  -> chosen = the cheapest safe plan of the round, rejected = the anchor
  - anchor safe    -> chosen = the anchor, rejected = the unsafe perturbation nearest the anchor (if there is one)
Unsafe is the teacher's rule: a room more than 1 K beyond min(10 C, default min) / max(32 C, default max), or a cost
above 2 x default + 0.005. Rows: {"prompt": [system, user], "chosen": [assistant], "rejected": [assistant]}, the
format Halo's DPO and SMPO trainers read. Train split only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from build_sft import plan_text, reword  # noqa: E402
from plan_space import KNOBS  # noqa: E402
from refine import FLOOR, HI_K, LO_K, RATIO  # noqa: E402
from search_plans import plan_key, round1_plans  # noqa: E402


def load_defaults(items: dict) -> dict:
    out = {}
    for path in sorted((HERE / "runs").glob("search*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            if "cost" in r and r["item"] in items and plan_key(r["plan"]) == plan_key(round1_plans(items[r["item"]])[0]):
                out[r["item"]] = r
    return out


def is_safe(r: dict, d: dict) -> bool:
    lo = min(LO_K, d["min_zone_k"]) - 1
    hi = max(HI_K, d["max_zone_k"]) + 1
    return lo <= r["min_zone_k"] and r["max_zone_k"] <= hi and r["cost"] <= RATIO * d["cost"] + FLOOR


def dist(a: dict, b: dict) -> float:
    return sum(((a[k] - b[k]) / (hi - lo)) ** 2 for k, (lo, hi, _) in KNOBS.items()) ** 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", nargs="+", required=True)
    ap.add_argument("--paraphrases", default="")
    ap.add_argument("--max-anchor-safe", type=float, default=1.0,
                    help="cap the anchor-safe pairs at this multiple of the anchor-unsafe ones (1 = at most as many)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(task.DATA / "items.jsonl")}
    bank = json.load(open(args.paraphrases))["paraphrases"] if args.paraphrases else None
    defaults = load_defaults(items)
    rng = random.Random(args.seed)
    unsafe_anchor, safe_anchor, stats = [], [], Counter()
    for path in args.scored:
        tag = Path(path).stem.split("_")[0]
        by_item = defaultdict(list)
        for line in open(path):
            r = json.loads(line)
            if "cost" in r:
                by_item[r["item"]].append(r)
        for iid, rs in by_item.items():
            d, it = defaults.get(iid), items.get(iid)
            if d is None or it is None or it["split"] != "train":
                continue
            anchor = next((r for r in rs if r.get("sample") == 0), None)
            if anchor is None or len(rs) < 2:
                continue
            stats[f"{tag} days"] += 1
            safe = [r for r in rs if is_safe(r, d)]
            unsafe = [r for r in rs if not is_safe(r, d)]
            if not is_safe(anchor, d):
                stats[f"{tag} anchor unsafe"] += 1
                if not safe:
                    stats[f"{tag} no safe plan"] += 1
                    continue
                best = min(safe, key=lambda r: r["cost"])
                unsafe_anchor.append((tag, iid, best["plan"], anchor["plan"]))
            elif unsafe:
                near = min(unsafe, key=lambda r: dist(r["plan"], anchor["plan"]))
                safe_anchor.append((tag, iid, anchor["plan"], near["plan"]))
    rng.shuffle(safe_anchor)
    safe_anchor = safe_anchor[:int(args.max_anchor_safe * len(unsafe_anchor))]
    rows = []
    for kind, group in (("anchor_unsafe", unsafe_anchor), ("anchor_safe", safe_anchor)):
        for tag, iid, chosen, rejected in group:
            it = items[iid]
            if bank and it.get("note"):
                it = reword({**it, "id": f"{iid}#{tag}"}, bank)  # a fresh wording draw per round
            rows.append({"prompt": task.messages(it),
                         "chosen": [{"role": "assistant", "content": plan_text(chosen)}],
                         "rejected": [{"role": "assistant", "content": plan_text(rejected)}],
                         "id": iid, "round": tag, "kind": kind})
    rng.shuffle(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:  # prompt/chosen/rejected only; ids go to a side file
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("prompt", "chosen", "rejected")}) + "\n")
    with open(str(args.out) + ".meta", "w") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in ("id", "round", "kind")}) + "\n")
    for k in sorted(stats):
        print(f"{k:28s} {stats[k]}")
    print(f"{len(rows)} pairs ({len(unsafe_anchor)} anchor-unsafe, {len(safe_anchor)} anchor-safe), "
          f"{len({r['id'] for r in rows})} distinct days -> {args.out}")


if __name__ == "__main__":
    main()
