"""Build SFT rows and eval prompts for the Matbench entry (official fold 0), with the Materials Project hint and
10 similar training compounds in every prompt.

    python3 -I build_sft.py ROOT OUT_DIR [--no-hint]

--no-hint drops the Materials Project line (sft_v1_nohint/ was instead made from sft_v1 by deleting that line, for an exact
ablation: sft_v1 was built before the neighbour order was made deterministic) from every prompt (ablation / Matbench-legal input); all else identical.

Training rows: fold-0 training rows of the 4 formula tasks (expt_gap, expt_is_metal, glass, steels), minus
  - any composition that appears in the fold-0 TEST set of expt_gap or expt_is_metal (the two tasks share
    compositions, so a test formula of one task must not be trained on through the other), and
  - a 10% validation slice of expt_gap / expt_is_metal compositions (chosen by hash), used to pick the epoch.
Neighbours ("similar compounds") always come from the training pool of the same task, never from val/test, and a
training row never sees itself.

Outputs (OUT_DIR): train.jsonl ({"messages": [...]}), val_<task>.jsonl and test_<task>.jsonl
({"id", "composition", "target", "messages"}), manifest.json (counts, leakage checks, hashes).
"""
import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prep import parse_formula  # noqa: E402

K = 10
SYSTEM = "You are a materials scientist. Answer with the requested value only."
TASKS = {
    # task: (matbench name, id prefix, question, answer formatter)
    "expt_gap": ("matbench_expt_gap", "mb-expt-gap",
                 "What is the experimentally measured band gap of {c}, in eV? Metals have a band gap of 0. "
                 "Reply with one number.", lambda y: f"{y:.2f}"),
    "expt_is_metal": ("matbench_expt_is_metal", "mb-expt-is-metal",
                      "Is {c} a metal or a non-metal, judged by its experimentally measured band gap? "
                      "Reply with one word: metal or non-metal.", lambda y: "metal" if y else "non-metal"),
    "glass": ("matbench_glass", "mb-glass",
              "Can the alloy {c} form a metallic glass (full bulk glass formation)? Reply with one word: yes or no.",
              lambda y: "yes" if y else "no"),
    "steels": ("matbench_steels", "mb-steels",
               "What is the yield strength of the steel with composition {c}, in MPa? Reply with one number.",
               lambda y: f"{y:.0f}"),
}
UNIT = {"expt_gap": "", "expt_is_metal": "", "glass": "", "steels": ""}


def key(f):
    return tuple(sorted((el, round(x, 4)) for el, x in parse_formula(f).items()))


def l1(a, b):
    # sorted: set order follows the per-process hash seed, which changed float sums and so near-tie neighbours
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in sorted(set(a) | set(b)))


def mp_table(root):
    mp = json.load(gzip.open(root / "data/mp_nostruct.json.gz"))
    ci = {c: i for i, c in enumerate(mp["columns"])}
    best = {}
    for r in mp["data"]:
        try:
            k = key(r[ci["formula"]])
        except Exception:  # noqa: BLE001
            continue
        eh, g = r[ci["e_hull"]], r[ci["gap pbe"]]
        if eh is None or g is None:
            continue
        n = best.get(k, (None, None, 0))[2] + 1
        if k not in best or eh < best[k][0]:
            best[k] = (eh, g, n)
        else:
            best[k] = (best[k][0], best[k][1], n)
    return best


def hint(mp, c):
    b = mp.get(key(c))
    if b is None:
        return "Materials Project (DFT-PBE): no entry for this composition."
    eh, g, n = b
    return (f"Materials Project (DFT-PBE), most stable of {n} entr{'y' if n == 1 else 'ies'}: "
            f"band gap {g:.2f} eV, energy above hull {eh:.3f} eV/atom.")


def prompt(task, c, shots, mp):
    q, fmt = TASKS[task][2], TASKS[task][3]
    ex = "\n".join(f"{nc}: {fmt(ny)}" for nc, ny in shots)
    h = "" if mp is None else f"{hint(mp, c)}\n"
    user = f"Composition: {c}\n{h}Measured values for similar compounds:\n{ex}\n\n{q.format(c=c)}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def main(root, out, no_hint=False):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    splits = json.load(open(root / "data/matbench_v0.1_validation.json"))["splits"]
    mp = None if no_hint else mp_table(root)
    data = {}
    for task, (name, prefix, *_rest) in TASKS.items():
        d = json.load(gzip.open(root / f"data/{name}.json.gz"))
        nz = len(str(len(d["data"])))  # matbench pads ids to the digit count of the dataset size
        rows = {f"{prefix}-{i + 1:0{nz}d}": (c, y) for i, (c, y) in zip(d["index"], d["data"])}
        f0 = splits[name]["fold_0"]
        data[task] = {"train": [(m, *rows[m]) for m in f0["train"]], "test": [(m, *rows[m]) for m in f0["test"]]}
    test_keys = {key(c) for t in ("expt_gap", "expt_is_metal") for _, c, _ in data[t]["test"]}

    def is_val(c):
        return int(hashlib.sha256(json.dumps(key(c)).encode()).hexdigest(), 16) % 10 == 0

    train_rows, manifest = [], {"tasks": {}}
    for task in TASKS:
        tr = [r for r in data[task]["train"] if key(r[1]) not in test_keys]
        dropped = len(data[task]["train"]) - len(tr)
        if task in ("expt_gap", "expt_is_metal"):
            val = [r for r in tr if is_val(r[1])]
            tr = [r for r in tr if not is_val(r[1])]
        else:
            val = []
        pool = [(m, c, y, parse_formula(c)) for m, c, y in tr]

        def shots_for(c, exclude=None):
            f = parse_formula(c)
            nb = sorted((p for p in pool if p[0] != exclude), key=lambda p: l1(f, p[3]))[:K]
            return [(nc, ny) for _, nc, ny, _ in reversed(nb)]

        fmt = TASKS[task][3]
        for m, c, y in tr:
            msgs = prompt(task, c, shots_for(c, exclude=m), mp) + [{"role": "assistant", "content": fmt(y)}]
            train_rows.append({"messages": msgs, "task": task, "id": m})
        for split, rows in (("val", val), ("test", data[task]["test"] if task in ("expt_gap", "expt_is_metal") else [])):
            if not rows:
                continue
            with open(out / f"{split}_{task}.jsonl", "w") as fh:
                for m, c, y in rows:
                    fh.write(json.dumps({"id": m, "composition": c, "target": y,
                                         "messages": prompt(task, c, shots_for(c), mp)}) + "\n")
        manifest["tasks"][task] = {"train": len(tr), "val": len(val), "dropped_as_test_overlap": dropped,
                                   "test": len(data[task]["test"]) if task in ("expt_gap", "expt_is_metal") else 0}
    # leakage check: no training composition of any task equals a test composition of expt_gap / expt_is_metal
    train_keys = {key(r["messages"][1]["content"].split("\n")[0][len("Composition: "):]) for r in train_rows}
    manifest["leak_train_test_overlap"] = len(train_keys & test_keys)
    import random
    random.Random(0).shuffle(train_rows)
    with open(out / "train.jsonl", "w") as fh:
        for r in train_rows:
            fh.write(json.dumps({"messages": r["messages"]}) + "\n")
    manifest["train_total"] = len(train_rows)
    manifest["no_hint"] = no_hint
    manifest["mp_hint_coverage_train"] = 0.0 if no_hint else round(sum("no entry" not in r["messages"][1]["content"] for r in train_rows) / len(train_rows), 3)
    for f in sorted(out.glob("*.jsonl")):
        manifest.setdefault("sha256", {})[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], no_hint="--no-hint" in sys.argv[3:])
