"""Test prompts for Matbench's other two formula-only tasks (glass, steels) for one split, for the models trained by
build_data.py (which trains on these tasks' training rows but writes test prompts only for expt_gap / expt_is_metal).

    python3 -I build_extra_tests.py DATA_DIR OUT_DIR --fold K

Same rules as training: a task's neighbour pool is its training rows minus any composition in the expt_gap /
expt_is_metal test sets or in the task's own test set (exactly the rows the model was trained on).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission" / "matbench_v0.1_gpt-oss-20b_LoRA_kNN"))
from build_data import K, SYSTEM, TASKS, key, l1, load, parse_formula  # noqa: E402

EXTRA = ("glass", "steels")


def main(data_dir, out, fold):
    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    splits = json.load(open(data_dir / "matbench_v0.1_validation.json"))["splits"]
    data = {t: load(data_dir, t, fold, splits) for t in TASKS}
    own_test = {t: {key(c) for _, c, _ in data[t]["test"]} for t in TASKS}
    all_test = own_test["expt_gap"] | own_test["expt_is_metal"]
    report = {"fold": fold}
    for task in EXTRA:
        tr = [r for r in data[task]["train"] if key(r[1]) not in all_test and key(r[1]) not in own_test[task]]
        pool = [(m, c, y, parse_formula(c)) for m, c, y in tr]
        test = data[task]["test"]
        with open(out / f"test_{task}.jsonl", "w") as fh:
            for m, c, y in test:
                f = parse_formula(c)
                nb = sorted(pool, key=lambda p: (l1(f, p[3]), p[0]))[:K]
                ex = "\n".join(f"{nc}: {TASKS[task][3](ny)}" for _, nc, ny, _ in reversed(nb))
                user = f"Composition: {c}\nMeasured values for similar compounds:\n{ex}\n\n{TASKS[task][2].format(c=c)}"
                fh.write(json.dumps({"id": m, "composition": c, "target": y, "messages": [
                    {"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}) + "\n")
        pool_keys = {key(c) for _, c, _ in tr}
        report[task] = {"pool": len(tr), "test": len(test),
                        "test_in_own_pool": sum(key(c) in pool_keys for _, c, _ in test)}  # must be 0
    # how many glass / steels test compositions appear anywhere in training (any task, other property): disclosure only
    train_keys = set()
    for t in TASKS:
        train_keys |= {key(c) for _, c, _ in data[t]["train"] if key(c) not in all_test and key(c) not in own_test[t]}
    for task in EXTRA:
        report[task]["test_in_any_training_row"] = sum(key(c) in train_keys for _, c, _ in data[task]["test"])
    (out / "manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], fold=int(a[a.index("--fold") + 1]) if "--fold" in a else 0)
