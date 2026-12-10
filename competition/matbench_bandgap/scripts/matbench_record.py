"""Turn our per-split predictions into Matbench's official results file with Matbench's own record step.
Runs in .venv-matbench with the official repo's package on the path:

    MATMINER_DATA=data PYTHONPATH=reference_repos/matbench_official \
        .venv-matbench/bin/python scripts/matbench_record.py --pred expt_gap:0=runs/sft_eval/f3e2 ... \
        --out submission/results.json.gz [--allow-partial]

--pred TASK:FOLD=DIR   DIR holds test_<task>.jsonl replies from scripts/modal_eval_sft.py for that split.
Band gap: the parsed number (unparseable -> 0.0, as in our scorer). Metal: P(metal) from the first answer token's
log-probs (Matbench requires probabilities for new classification results since 10 Nov 2026).
Without --allow-partial every split of every task named must be present.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from score import parse_gap  # noqa: E402

from matbench.bench import MatbenchBenchmark  # noqa: E402

NAMES = {"expt_gap": "matbench_expt_gap", "expt_is_metal": "matbench_expt_is_metal"}


def p_metal(row):
    t = row.get("first_top_logprobs")
    if not t:
        raise ValueError(f"{row['id']}: no first-token log-probs recorded; rerun the eval with probabilities")
    m = sum(math.exp(v) for k, v in t.items() if k.strip().lower().startswith("metal"))
    n = sum(math.exp(v) for k, v in t.items() if k.strip().lower().startswith("non"))
    return m / (m + n) if m + n > 0 else 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    preds = {}
    for spec in a.pred:
        tf, d = spec.split("=", 1)
        task, fold = tf.split(":")
        rows = [json.loads(l) for l in open(Path(d) / f"test_{task}.jsonl") if l.strip()]
        if task == "expt_gap":
            vals = {r["id"]: float(parse_gap(r.get("content")) or 0.0) for r in rows}
        else:
            vals = {r["id"]: float(p_metal(r)) for r in rows}
        preds.setdefault(task, {})[int(fold)] = vals
    mb = MatbenchBenchmark(autoload=False, subset=[NAMES[t] for t in preds])
    for task in mb.tasks:
        short = next(k for k, v in NAMES.items() if v == task.dataset_name)
        task.load()
        for fold in task.folds:
            if fold not in preds[short]:
                if a.allow_partial:
                    continue
                raise SystemExit(f"{short}: split {fold} has no predictions")
            ids = list(task.get_test_data(fold, include_target=False).index)
            missing = [i for i in ids if i not in preds[short][fold]]
            if missing:
                raise SystemExit(f"{short} split {fold}: {len(missing)} test ids without a prediction, e.g. {missing[:3]}")
            task.record(fold, [preds[short][fold][i] for i in ids])
            print(task.dataset_name, fold, {k: round(v, 4) for k, v in task.results[task.folds_map[fold]]["scores"].items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    mb.to_file(a.out)
    print("valid:", mb.is_valid, "| complete:", mb.is_complete, "| wrote", a.out)


if __name__ == "__main__":
    main()
