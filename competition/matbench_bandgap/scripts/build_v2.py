"""Build v2 SFT data for the Matbench gpt-oss entry (Halo). Same splits, validation slice and leakage rules as
build_sft.py (v1); three switches add the v2 changes one at a time:

    python3 -I build_v2.py ROOT OUT_DIR --hints {mp,all} [--dc] [--hurdle]

--hints mp     v1's single Materials Project line (used to make v1-format prompts for the fresh set)
--hints all    four computed-gap sources, each labelled with its method: Materials Project PBE, Alexandria SCAN,
               SNUMAT HSE06, JARVIS TBmBJ (run A)
--dc           add Dong & Cole (2022) text-mined measured gaps as extra band-gap training rows and as neighbours
               (run B): every new composition, median over distinct papers (DOIs), dropped when the papers disagree
               (median absolute deviation > 0.5 eV); never a Matbench composition (any task, any split), never a
               fresh-set composition. Single-paper values match Matbench to 0.021 eV MAE where both exist.
--hurdle       band-gap answers say metal / non-metal first: "metal, 0.00" or "non-metal, 1.23" (run C)

Fresh set (always written, fresh_expt_gap.jsonl): Dong & Cole compositions reported by >= 3 distinct papers that agree
within 0.3 eV, absent from Zhuo et al.'s raw 6,354-row compilation (Matbench's source) and from every Matbench
task; up to 300 chosen by hash. Never trained on. Labels = median of the per-paper values.

--extra_tests  also write test_glass / test_steels (fold-0 test rows, same pool and hints as training); other files unchanged
--holdout      (v3, the Halo entry) also hold out every other Dong & Cole composition reported by exactly 2 papers
               that agree within 0.3 eV (same exclusions as the fresh set): never trained on, never a neighbour.
               Written as blind_expt_gap.jsonl (all of them, ordered by hash) and used as the fresh-item generator's
               pool (scripts/make_fresh.py). Without --holdout the output is unchanged (v2a/v2b/v2c reproduce).
"""
import ast
import csv
import gzip
import hashlib
import json
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_sft import K, SYSTEM, TASKS, hint as mp_hint_line, key, l1, mp_table  # noqa: E402
from coverage_extra import key_dict, load_sources, num  # noqa: E402
from prep import parse_formula  # noqa: E402

csv.field_size_limit(10 ** 9)
SOURCES = [("Alexandria SCAN", "Alexandria (DFT-SCAN)"), ("SNUMAT HSE", "SNUMAT (DFT-HSE06)"),
           ("JARVIS TBmBJ", "JARVIS (DFT-TBmBJ)")]
GAP_HURDLE_Q = ("What is the experimentally measured band gap of {c}, in eV? First say whether it is a metal or a "
                "non-metal, then give the gap (0 for metals). Reply in the form: metal, 0.00 or non-metal, 1.23.")


def hint_block(c, mp, extra, mode):
    if mode == "mp":
        return mp_hint_line(mp, c)
    k = key(c)
    lines = []
    b = mp.get(k)
    if b is not None:
        eh, g, n = b
        lines.append(f"- Materials Project (DFT-PBE), most stable of {n} entr{'y' if n == 1 else 'ies'}: "
                     f"{g:.2f} eV, {eh:.3f} eV/atom above hull")
    for src, label in SOURCES:
        v = extra[src].get(k)
        if v is not None:
            lines.append(f"- {label}: {v:.2f} eV")
    if not lines:
        return "Computed band gaps: none found in Materials Project, Alexandria, SNUMAT or JARVIS."
    return "Computed band gaps for this composition:\n" + "\n".join(lines)


def fmt_formula(comp):
    out = []
    for el, x in comp.items():
        if abs(x - 1) < 1e-9:
            out.append(el)
        elif abs(x - round(x)) < 1e-9:
            out.append(f"{el}{int(round(x))}")
        else:
            out.append(f"{el}{x:g}")
    return "".join(out)


def dong_cole(path):
    """composition key -> (formula string, {doi: [values]})"""
    acc = {}
    for r in csv.DictReader(open(path, encoding="utf-8", errors="replace")):
        v = num(r.get("Value", "").strip("[]").split(",")[0]) if r.get("Value") else None
        if v is None or not (0 < v < 15):
            continue
        try:
            comp = ast.literal_eval(r["Composition"])
            if not isinstance(comp, dict) or not comp or not all(isinstance(x, (int, float)) and x > 0 for x in comp.values()):
                continue
            comp = {str(el): float(x) for el, x in comp.items()}
            k = key_dict(comp)
            parse_formula(fmt_formula(comp))  # must round-trip through the formula parser used everywhere else
        except Exception:  # noqa: BLE001
            continue
        f, by_doi = acc.setdefault(k, (fmt_formula(comp), {}))
        by_doi.setdefault(r.get("DOI") or f"nodoi-{len(by_doi)}", []).append(v)
    return acc


def main(root, out, hints="all", dc=False, hurdle=False, holdout=False, extra_tests=False):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    E = root / "data/extra"
    splits = json.load(open(root / "data/matbench_v0.1_validation.json"))["splits"]
    mp = mp_table(root)
    extra = load_sources(E, root) if hints == "all" else None
    data, all_mb_keys = {}, set()
    for task, (name, prefix, *_r) in TASKS.items():
        d = json.load(gzip.open(root / f"data/{name}.json.gz"))
        nz = len(str(len(d["data"])))
        rows = {f"{prefix}-{i + 1:0{nz}d}": (c, y) for i, (c, y) in zip(d["index"], d["data"])}
        f0 = splits[name]["fold_0"]
        data[task] = {"train": [(m, *rows[m]) for m in f0["train"]], "test": [(m, *rows[m]) for m in f0["test"]]}
        if task in ("expt_gap", "expt_is_metal"):
            all_mb_keys |= {key(c) for c, _ in rows.values()}
    test_keys = {key(c) for t in ("expt_gap", "expt_is_metal") for _, c, _ in data[t]["test"]}

    # Dong & Cole: fresh set + extra training rows
    zr = json.load(gzip.open(E / "zhuo_expt_gap/expt_gap.json.gz"))
    zhuo_keys = set()
    for f, _ in zr["data"]:
        try:
            zhuo_keys.add(key(f))
        except Exception:  # noqa: BLE001
            pass
    dcs = dong_cole(E / "dong_cole/Bandpgap_database_v2/Bandgap.csv")
    per = {k: (f, [st.median(v) for v in by.values()]) for k, (f, by) in dcs.items()}
    fresh_pool = sorted(k for k, (f, vals) in per.items() if len(vals) >= 3 and max(vals) - min(vals) <= 0.3
                        and k not in zhuo_keys and k not in all_mb_keys)
    fresh_pool.sort(key=lambda k: hashlib.sha256(json.dumps(k).encode()).hexdigest())
    fresh = fresh_pool[:300]
    fresh_set = set(fresh)
    blind = []
    if holdout:  # exactly 2 agreeing papers, same exclusions as the fresh set
        blind = sorted(k for k, (f, vals) in per.items() if len(vals) == 2 and max(vals) - min(vals) <= 0.3
                       and k not in zhuo_keys and k not in all_mb_keys)
        blind.sort(key=lambda k: hashlib.sha256(json.dumps(k).encode()).hexdigest())
        fresh_set |= set(blind)  # excluded from training rows and neighbours below
    def mad(vals):
        m = st.median(vals)
        return st.median(abs(v - m) for v in vals)
    dc_train = sorted((per[k][0], st.median(per[k][1])) for k, (f, vals) in per.items()
                      if mad(vals) <= 0.5 and k not in all_mb_keys and k not in fresh_set)

    def is_val(c):
        return int(hashlib.sha256(json.dumps(key(c)).encode()).hexdigest(), 16) % 10 == 0

    def user_text(task, c, shots):
        q = GAP_HURDLE_Q if (hurdle and task == "expt_gap") else TASKS[task][2]
        fmt = TASKS[task][3]
        ex = "\n".join(f"{nc}: {fmt(ny)}" for nc, ny in shots)
        h = hint_block(c, mp, extra, hints)
        return f"Composition: {c}\n{h}\nMeasured values for similar compounds:\n{ex}\n\n{q.format(c=c)}"

    def answer(task, y):
        if hurdle and task == "expt_gap":
            return "metal, 0.00" if y == 0 else f"non-metal, {y:.2f}"
        return TASKS[task][3](y)

    train_rows, manifest = [], {"variant": {"hints": hints, "dc": dc, "hurdle": hurdle}, "tasks": {}}
    for task in TASKS:
        tr = [r for r in data[task]["train"] if key(r[1]) not in test_keys]
        dropped = len(data[task]["train"]) - len(tr)
        val = [r for r in tr if is_val(r[1])] if task in ("expt_gap", "expt_is_metal") else []
        tr = [r for r in tr if not is_val(r[1])] if task in ("expt_gap", "expt_is_metal") else tr
        extra_rows = [(f"dc-{i:05d}", c, y) for i, (c, y) in enumerate(dc_train)] if (dc and task == "expt_gap") else []
        pool = [(m, c, y, parse_formula(c)) for m, c, y in tr + extra_rows]

        def shots_for(c, exclude=None):
            f = parse_formula(c)
            nb = sorted((p for p in pool if p[0] != exclude), key=lambda p: (l1(f, p[3]), p[0]))[:K]
            return [(nc, ny) for _, nc, ny, _ in reversed(nb)]

        for m, c, y in tr + extra_rows:
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(task, c, shots_for(c, m))},
                    {"role": "assistant", "content": answer(task, y)}]
            train_rows.append({"messages": msgs, "task": task, "id": m})
        evals = [("val", val), ("test", data[task]["test"] if (extra_tests or task in ("expt_gap", "expt_is_metal")) else [])]
        if task == "expt_gap":
            evals.append(("fresh", [(f"fresh-{i:03d}", per[k][0], round(st.median(per[k][1]), 4)) for i, k in enumerate(fresh)]))
            if blind:
                evals.append(("blind", [(f"blind-{i:03d}", per[k][0], round(st.median(per[k][1]), 4)) for i, k in enumerate(blind)]))
        for split, rows in evals:
            if not rows:
                continue
            with open(out / f"{split}_{task}.jsonl", "w") as fh:
                for m, c, y in rows:
                    fh.write(json.dumps({"id": m, "composition": c, "target": y, "messages": [
                        {"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(task, c, shots_for(c))}]}) + "\n")
        manifest["tasks"][task] = {"train": len(tr), "extra_dong_cole": len(extra_rows), "val": len(val),
                                   "dropped_as_test_overlap": dropped}
    tr_keys = {key(r["messages"][1]["content"].split("\n")[0][len("Composition: "):]) for r in train_rows}
    manifest["leak_train_vs_test"] = len(tr_keys & test_keys)
    manifest["leak_train_vs_fresh"] = len(tr_keys & fresh_set)
    manifest["fresh"] = {"n": len(fresh), "pool": len(fresh_pool), "rule": ">=3 DOIs, spread <=0.3 eV, not in Zhuo raw or Matbench"}
    if blind:
        manifest["blind"] = {"n": len(blind), "rule": "exactly 2 DOIs, spread <=0.3 eV, not in Zhuo raw or Matbench"}
        manifest["leak_train_vs_blind"] = len(tr_keys & set(blind))
    manifest["dong_cole_train_available"] = len(dc_train)
    random.Random(0).shuffle(train_rows)
    with open(out / "train.jsonl", "w") as fh:
        for r in train_rows:
            fh.write(json.dumps({"messages": r["messages"]}) + "\n")
    manifest["train_total"] = len(train_rows)
    for f in sorted(out.glob("*.jsonl")):
        manifest.setdefault("sha256", {})[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], hints=a[a.index("--hints") + 1] if "--hints" in a else "all", dc="--dc" in a, hurdle="--hurdle" in a,
         holdout="--holdout" in a, extra_tests="--extra_tests" in a)
