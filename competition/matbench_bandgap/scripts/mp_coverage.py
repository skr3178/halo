"""How many Matbench expt formulas have a Materials Project (2018 snapshot) match, and how good is the PBE gap as a hint.

    python3 -I mp_coverage.py ROOT
"""
import gzip, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from prep import parse_formula  # noqa: E402

root = Path(sys.argv[1])
def key(f):
    return tuple(sorted((el, round(x, 4)) for el, x in parse_formula(f).items()))

mp = json.load(gzip.open(root / "data/mp_nostruct.json.gz"))
cols = mp["columns"]; ci = {c: i for i, c in enumerate(cols)}
best = {}
for r in mp["data"]:
    try:
        k = key(r[ci["formula"]])
    except Exception:
        continue
    eh, gap = r[ci["e_hull"]], r[ci["gap pbe"]]
    if eh is None or gap is None:
        continue
    if k not in best or eh < best[k][0]:
        best[k] = (eh, gap, r[ci["mpid"]])
print("MP entries", len(mp["data"]), "unique compositions", len(best))
splits = json.load(open(root / "data/matbench_v0.1_validation.json"))["splits"]
out = {}
for task, name, prefix in [("expt_gap", "matbench_expt_gap", "mb-expt-gap"),
                           ("expt_is_metal", "matbench_expt_is_metal", "mb-expt-is-metal")]:
    d = json.load(gzip.open(root / f"data/{name}.json.gz"))
    rows = {f"{prefix}-{i + 1:04d}": (c, y) for i, (c, y) in zip(d["index"], d["data"])}
    fold = splits[name]["fold_0"]
    def m(ids):
        res = []
        for mid in ids:
            c, y = rows[mid]
            b = best.get(key(c))
            res.append((c, y, b))
        return res
    tr, te = m(fold["train"]), m(fold["test"])
    cov_tr = sum(b is not None for _, _, b in tr) / len(tr); cov_te = sum(b is not None for _, _, b in te) / len(te)
    integer = sum(all(abs(v - round(v)) < 1e-6 for v in __import__("re").findall(r"\d*\.?\d+", c) and map(float, __import__("re").findall(r"\d*\.?\d+", c))) for c, _, _ in te)
    s = {"coverage_train": round(cov_tr, 3), "coverage_test": round(cov_te, 3), "n_test": len(te)}
    if task == "expt_gap":
        pts = [(b[1], y) for _, y, b in tr if b is not None]
        n = len(pts); mx = sum(p for p, _ in pts) / n; my = sum(y for _, y in pts) / n
        a = sum((p - mx) * (y - my) for p, y in pts) / sum((p - mx) ** 2 for p, _ in pts); bb = my - a * mx
        tm = [(b[1], y) for _, y, b in te if b is not None]
        s["fit_expt_vs_pbe"] = f"expt = {a:.2f} * pbe + {bb:.2f} (train matched n={n})"
        s["test_matched_mae_raw_pbe"] = round(sum(abs(p - y) for p, y in tm) / len(tm), 3)
        s["test_matched_mae_fit"] = round(sum(abs(max(0, a * p + bb) - y) for p, y in tm) / len(tm), 3)
        s["test_matched_n"] = len(tm)
        s["test_matched_share_metal(expt=0)"] = round(sum(y == 0 for _, y in tm) / len(tm), 3)
        s["test_unmatched_share_metal"] = round(sum(y == 0 for _, y, b in te if b is None) / max(1, sum(b is None for *_, b in te)), 3)
    else:
        tm = [(b[1], y) for _, y, b in te if b is not None]
        pos = sum(y for _, y in tm); neg = len(tm) - pos
        tp = sum((p == 0) and y for p, y in tm); tn = sum((p > 0) and (not y) for p, y in tm)
        s["test_matched_bacc_pbe_gap0"] = round(0.5 * (tp / pos + tn / neg), 3)
        s["test_matched_n"] = len(tm)
    out[task] = s
print(json.dumps(out, indent=2))
(root / "runs/mp_coverage.json").write_text(json.dumps(out, indent=2))
