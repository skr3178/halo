"""Formula-only SFT data for the Matbench-eligible entry: the chemical formula plus that split's own training data,
nothing else (no DFT hints, no outside data). Works for any official split, so the same code builds the Matbench
submission's per-split models.

    python3 -I build_formula.py ROOT OUT_DIR [--fold K] [--tasks expt_gap,expt_is_metal,glass,steels]
                                [--hurdle] [--elem data/element_props.json] [--fresh sft_v2a/fresh_expt_gap.jsonl]

Prompt: formula, optional element-property line (--elem: fraction-weighted mean and min-max range of periodic-table
properties of the formula's elements, from pymatgen; a function of the formula alone), 10 most similar training
compositions of the same task with their measured values, the question.
--hurdle: band-gap answers say metal / non-metal first ("metal, 0.00", "non-metal, 1.23").

Leakage rules (as build_sft.py v1):
  - rows of a task never include that task's test compositions (Matbench folds are disjoint within a task);
  - when both expt_gap and expt_is_metal are in the mix, a training row of either task is dropped if its composition
    is in the test set of either task (the two tasks share compositions);
  - validation slice (to pick the epoch): expt_gap / expt_is_metal compositions with sha256(key) % 10 == 0 that are in
    neither task's test set; the same rule in every variant, so validation sets match across runs of one split.
Neighbours come only from the same task's training pool (never validation or test); a row never sees itself.
"""
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_sft import K, SYSTEM, TASKS, key, l1  # noqa: E402
from build_v2 import GAP_HURDLE_Q  # noqa: E402
from prep import parse_formula  # noqa: E402

PROPS = [("X", "electronegativity", "{:.2f}"), ("atomic_radius", "atomic radius (Å)", "{:.2f}"),
         ("row", "period", "{:.1f}"), ("group", "group", "{:.1f}"), ("nvalence", "valence electrons", "{:.1f}")]


def elem_line(c, props):
    f = parse_formula(c)
    parts = []
    for p, label, fmt in PROPS:
        vals = [(x, props[el][p]) for el, x in f.items() if el in props and props[el].get(p) is not None]
        if not vals:
            continue
        w = sum(x for x, _ in vals)
        mean = sum(x * v for x, v in vals) / w
        lo, hi = min(v for _, v in vals), max(v for _, v in vals)
        parts.append(f"{label} {fmt.format(mean)} ({fmt.format(lo)} to {fmt.format(hi)})")
    return "Element properties, composition-weighted mean (min to max): " + "; ".join(parts) + "."


def main(root, out, fold=0, tasks=None, hurdle=False, elem=None, fresh=None):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = tasks or list(TASKS)
    props = json.load(open(root / elem)) if elem else None
    splits = json.load(open(root / "data/matbench_v0.1_validation.json"))["splits"]
    data = {}
    for task in tasks:
        name, prefix = TASKS[task][0], TASKS[task][1]
        d = json.load(gzip.open(root / f"data/{name}.json.gz"))
        nz = len(str(len(d["data"])))
        rows = {f"{prefix}-{i + 1:0{nz}d}": (c, y) for i, (c, y) in zip(d["index"], d["data"])}
        f = splits[name][f"fold_{fold}"]
        data[task] = {"train": [(m, *rows[m]) for m in f["train"]], "test": [(m, *rows[m]) for m in f["test"]]}
    pair = [t for t in ("expt_gap", "expt_is_metal") if t in tasks]
    # both tasks' test keys always define the validation rule; they define the drop only when both are trained
    all_test = set()
    for t in ("expt_gap", "expt_is_metal"):
        name, prefix = TASKS[t][0], TASKS[t][1]
        d = json.load(gzip.open(root / f"data/{name}.json.gz"))
        nz = len(str(len(d["data"])))
        rows = {f"{prefix}-{i + 1:0{nz}d}": c for i, (c, _) in zip(d["index"], d["data"])}
        all_test |= {key(rows[m]) for m in splits[name][f"fold_{fold}"]["test"]}
    drop_keys = all_test if len(pair) == 2 else set()

    def is_val(c):
        return key(c) not in all_test and int(hashlib.sha256(json.dumps(key(c)).encode()).hexdigest(), 16) % 10 == 0

    def user_text(task, c, shots):
        q = GAP_HURDLE_Q if (hurdle and task == "expt_gap") else TASKS[task][2]
        ex = "\n".join(f"{nc}: {TASKS[task][3](ny)}" for nc, ny in shots)
        e = f"{elem_line(c, props)}\n" if props else ""
        return f"Composition: {c}\n{e}Measured values for similar compounds:\n{ex}\n\n{q.format(c=c)}"

    def answer(task, y):
        if hurdle and task == "expt_gap":
            return "metal, 0.00" if y == 0 else f"non-metal, {y:.2f}"
        return TASKS[task][3](y)

    train_rows, manifest = [], {"fold": fold, "tasks_trained": tasks, "hurdle": hurdle, "elem": bool(elem), "tasks": {}}
    own_test = {t: {key(c) for _, c, _ in data[t]["test"]} for t in tasks}
    for task in tasks:
        tr = [r for r in data[task]["train"] if key(r[1]) not in drop_keys and key(r[1]) not in own_test[task]]
        dropped = len(data[task]["train"]) - len(tr)
        if task in pair:
            val = [r for r in tr if is_val(r[1])]
            tr = [r for r in tr if not is_val(r[1])]
        else:
            val = []
        pool = [(m, c, y, parse_formula(c)) for m, c, y in tr]

        def shots_for(c, exclude=None):
            f = parse_formula(c)
            nb = sorted((p for p in pool if p[0] != exclude), key=lambda p: (l1(f, p[3]), p[0]))[:K]
            return [(nc, ny) for _, nc, ny, _ in reversed(nb)]

        for m, c, y in tr:
            train_rows.append({"messages": [{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": user_text(task, c, shots_for(c, m))},
                                            {"role": "assistant", "content": answer(task, y)}]})
        evals = [("val", val), ("test", data[task]["test"] if task in pair else [])]
        if task == "expt_gap" and fresh:
            evals.append(("fresh", [(x["id"], x["composition"], x["target"]) for x in map(json.loads, open(root / fresh))]))
        for split, rows in evals:
            if not rows:
                continue
            with open(out / f"{split}_{task}.jsonl", "w") as fh:
                for m, c, y in rows:
                    fh.write(json.dumps({"id": m, "composition": c, "target": y, "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user_text(task, c, shots_for(c))}]}) + "\n")
        manifest["tasks"][task] = {"train": len(tr), "val": len(val), "dropped": dropped}
    tr_keys = {key(r["messages"][1]["content"].split("\n")[0][len("Composition: "):]) for r in train_rows}
    # must be 0: no training composition is a test composition of a task we evaluate
    manifest["leak_train_vs_test"] = len(tr_keys & set().union(*(own_test[t] for t in pair))) if pair else 0
    random.Random(fold).shuffle(train_rows)
    with open(out / "train.jsonl", "w") as fh:
        for r in train_rows:
            fh.write(json.dumps(r) + "\n")
    manifest["train_total"] = len(train_rows)
    for f in sorted(out.glob("*.jsonl")):
        manifest.setdefault("sha256", {})[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]

    def opt(n, d=None):
        return a[a.index(n) + 1] if n in a else d
    main(a[0], a[1], fold=int(opt("--fold", 0)), tasks=opt("--tasks").split(",") if opt("--tasks") else None,
         hurdle="--hurdle" in a, elem=opt("--elem"), fresh=opt("--fresh"))
