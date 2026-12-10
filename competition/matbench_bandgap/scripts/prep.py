"""Build few-shot / zero-shot prompts for Matbench expt_gap and expt_is_metal (official fold 0) + kNN baselines.

    python3 -I prep.py DATA_DIR OUT_DIR

Similar compounds = nearest training compositions by L1 distance between element-fraction vectors
(a cheap stand-in for ElMD). The kNN baseline uses exactly the examples the model sees, so the model's
score minus the kNN score is what the model adds on top of the lookup.
"""
import gzip
import json
import re
import sys
from pathlib import Path

K = 10
TASKS = {
    "expt_gap": ("matbench_expt_gap", "mb-expt-gap"),
    "expt_is_metal": ("matbench_expt_is_metal", "mb-expt-is-metal"),
}


def parse_formula(f: str) -> dict:
    """Parse formulas like 'Ag0.5Ge1Pb1.75S4' or 'Ag(W3Br7)2' into {element: amount}."""
    tokens = re.findall(r"([A-Z][a-z]?|\(|\)|\[|\]|\d*\.?\d+)", f)
    stack = [{}]
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in "([":
            stack.append({})
        elif t in ")]":
            grp = stack.pop()
            mult = 1.0
            if i + 1 < len(tokens) and re.fullmatch(r"\d*\.?\d+", tokens[i + 1]):
                mult = float(tokens[i + 1]); i += 1
            for el, n in grp.items():
                stack[-1][el] = stack[-1].get(el, 0) + n * mult
        elif re.fullmatch(r"[A-Z][a-z]?", t):
            n = 1.0
            if i + 1 < len(tokens) and re.fullmatch(r"\d*\.?\d+", tokens[i + 1]):
                n = float(tokens[i + 1]); i += 1
            stack[-1][t] = stack[-1].get(t, 0) + n
        i += 1
    comp = stack[0]
    tot = sum(comp.values())
    return {el: n / tot for el, n in comp.items()}


def l1(a: dict, b: dict) -> float:
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def fmt(v, task):
    return f"{v:.2f}" if task == "expt_gap" else ("metal" if v else "non-metal")


SYS = "You are a materials scientist. Answer with the requested value only, no explanation."
Q = {
    "expt_gap": ("What is the experimentally measured band gap, in eV, of the compound {c}? "
                 "Metals have a band gap of 0. Reply with a single number."),
    "expt_is_metal": ("Is the compound {c} a metal or a non-metal (based on its experimentally measured "
                      "band gap)? Reply with exactly one word: metal or non-metal."),
}


def main(data_dir: str, out_dir: str):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = json.load(open(data_dir / "matbench_v0.1_validation.json"))["splits"]
    baselines = {}
    for task, (name, prefix) in TASKS.items():
        d = json.load(gzip.open(data_dir / f"{name}.json.gz"))
        rows = {f"{prefix}-{i + 1:04d}": (c, y) for i, (c, y) in zip(d["index"], d["data"])}
        fold = splits[name]["fold_0"]
        train = [(mid, *rows[mid]) for mid in fold["train"]]
        trainf = [(mid, c, y, parse_formula(c)) for mid, c, y in train]
        items, knn_pred = [], []
        for mid in fold["test"]:
            c, y = rows[mid]
            f = parse_formula(c)
            nb = sorted(trainf, key=lambda t: l1(f, t[3]))[:K]
            shots = [(nc, ny) for _, nc, ny, _ in reversed(nb)]  # most similar last, nearest the question
            if task == "expt_gap":
                knn_pred.append(sum(ny for _, ny in shots) / K)
            else:
                knn_pred.append(sum(bool(ny) for _, ny in shots) > K / 2)
            q = Q[task].format(c=c)
            zs = [{"role": "system", "content": SYS}, {"role": "user", "content": q}]
            ex = "\n".join(f"{nc}: {fmt(ny, task)}" for nc, ny in shots)
            fs_user = (f"Measured values for similar compounds:\n{ex}\n\n{q}")
            fs = [{"role": "system", "content": SYS}, {"role": "user", "content": fs_user}]
            items.append({"id": mid, "composition": c, "target": y, "zs": zs, "knn": fs})
        (out_dir / f"{task}_fold0.jsonl").write_text("\n".join(json.dumps(x) for x in items) + "\n")
        ys = [x["target"] for x in items]
        if task == "expt_gap":
            mean_train = sum(y for _, _, y in train) / len(train)
            baselines[task] = {"n": len(ys),
                               "knn10_mae": sum(abs(p - y) for p, y in zip(knn_pred, ys)) / len(ys),
                               "dummy_mae": sum(abs(mean_train - y) for y in ys) / len(ys)}
        else:
            def bacc(pred):
                tp = sum(p and y for p, y in zip(pred, ys)); pos = sum(ys)
                tn = sum((not p) and (not y) for p, y in zip(pred, ys)); neg = len(ys) - pos
                return 0.5 * (tp / pos + tn / neg)
            baselines[task] = {"n": len(ys), "pos_rate": sum(ys) / len(ys), "knn10_bacc": bacc(knn_pred)}
    (out_dir / "baselines.json").write_text(json.dumps(baselines, indent=2))
    print(json.dumps(baselines, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
