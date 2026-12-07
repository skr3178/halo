"""Export the self-contained evaluation set: items with their default-plan results, and the building specs.

    python3 buildops/export_eval_data.py --out buildops/eval_data

The scenario folders (2 MB each) are not exported: judge_eval.py regenerates them from the building specs with
the kit's own generator, bit for bit (checked in Halo's image). Default-plan results come from the teacher
search; judge_eval.py can recompute them with --recompute_defaults.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path("/media/skr/storage/kaggle/halo/scratch/buildops_data")
KEEP = ("cost", "comfort", "energy", "carbon", "min_zone_k", "max_zone_k")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "eval_data"))
    ap.add_argument("--splits", nargs="+", default=["test", "fresh"])
    args = ap.parse_args()
    import sys
    sys.path.insert(0, str(HERE))
    from search_plans import plan_key, round1_plans

    out = Path(args.out)
    (out / "buildings").mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in open(DATA / "items.jsonl")]
    items = [it for it in items if it["split"] in args.splits]
    want = {it["id"]: plan_key(round1_plans(it)[0]) for it in items}
    defaults = {}
    for path in sorted((HERE / "runs").glob("search*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            if r.get("item") in want and "cost" in r and plan_key(r["plan"]) == want[r["item"]]:
                defaults[r["item"]] = {k: r[k] for k in KEEP if k in r}
    rows, buildings = [], set()
    for it in items:
        sdir = Path(it["config"]).parent
        rel = f"{it['split']}/{it['building']}/{it['preset']}"
        buildings.add((it["split"], it["building"]))
        row = {k: v for k, v in it.items() if k != "config"}
        row["scenario"] = rel
        row["default"] = defaults.get(it["id"])
        rows.append(row)
    for split, b in sorted(buildings):
        (out / "buildings" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(DATA / "buildings" / split / f"{b}.yaml", out / "buildings" / split / f"{b}.yaml")
    with open(out / "items.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    missing = sum(r["default"] is None for r in rows)
    print(f"{len(rows)} items, {len(buildings)} buildings -> {out} ({missing} without a default result)")


if __name__ == "__main__":
    main()
