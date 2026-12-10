"""Coverage and hint quality of extra computed-gap sources on Matbench expt_gap / expt_is_metal (fold 0), plus a
quality check of Dong & Cole text-mined gaps against Matbench's measured values.

    python3 -I coverage_extra.py ROOT     -> prints tables, writes runs/coverage_extra.json

For each source and each composition we keep one value: the lowest energy-above-hull entry where the source has one
(MP, JARVIS, Alexandria), else the median over entries (SNUMAT has no hull energy). Matching is by reduced element
fractions, the same key as the training data. Linear fits (measured = a * hint + b) use fold-0 TRAIN rows only.
"""
import ast
import bz2
import csv
import gzip
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prep import parse_formula  # noqa: E402

csv.field_size_limit(10 ** 9)


def key(f):
    return tuple(sorted((el, round(x, 4)) for el, x in parse_formula(f).items()))


def key_dict(d):
    tot = sum(d.values())
    return tuple(sorted((el, round(x / tot, 4)) for el, x in d.items()))


def best_by(entries):  # entries: key -> list of (energy_or_None, gap)
    out = {}
    for k, lst in entries.items():
        with_e = [x for x in lst if x[0] is not None]
        out[k] = min(with_e)[1] if with_e else st.median(g for _, g in lst)
    return out


def num(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def load_sources(E, root):
    src = {}
    # Materials Project 2018 (current hint)
    mp = json.load(gzip.open(root / "data/mp_nostruct.json.gz")); ci = {c: i for i, c in enumerate(mp["columns"])}
    acc = {}
    for r in mp["data"]:
        try:
            k = key(r[ci["formula"]])
        except Exception:  # noqa: BLE001
            continue
        g, eh = num(r[ci["gap pbe"]]), num(r[ci["e_hull"]])
        if g is not None:
            acc.setdefault(k, []).append((eh, g))
    src["MP PBE (current)"] = best_by(acc)
    # JARVIS
    j = json.load(open(E / "jarvis/jdft_3d-9-24-2025.json"))
    for field, name in (("optb88vdw_bandgap", "JARVIS OptB88vdW"), ("mbj_bandgap", "JARVIS TBmBJ"), ("hse_gap", "JARVIS HSE")):
        acc = {}
        for x in j:
            g = num(x.get(field))
            if g is None:
                continue
            try:
                k = key(x["formula"])
            except Exception:  # noqa: BLE001
                continue
            acc.setdefault(k, []).append((num(x.get("ehull")), g))
        src[name] = best_by(acc)
    # SNUMAT (semiconductors only; no hull energy)
    s = json.load(open(E / "snumat/snumat.json"))
    for field, name in (("Band_gap_HSE", "SNUMAT HSE"), ("Band_gap_GGA", "SNUMAT GGA")):
        acc = {}
        for x in s:
            g = num(x.get(field))
            if g is None:
                continue
            try:
                atoms = x.get("atoms") or {}
                if isinstance(atoms, str):
                    atoms = ast.literal_eval(atoms)
                els = atoms.get("elements") if isinstance(atoms, dict) else None
                if not els:
                    continue
                cnt = {}
                for el in els:
                    cnt[el] = cnt.get(el, 0) + 1
                k = key_dict(cnt)
            except Exception:  # noqa: BLE001
                continue
            acc.setdefault(k, []).append((None, g))
        src[name] = best_by(acc)
    # Alexandria SCAN
    a = json.load(bz2.open(E / "alexandria_scan/convex_hull_scan_2023.12.29.json.bz2"))["entries"]
    acc = {}
    for e in a:
        d = e.get("data", {})
        g = num(d.get("band_gap_ind"))
        if g is None:
            continue
        acc.setdefault(key_dict(e["composition"]), []).append((num(d.get("e_above_hull")), g))
    src["Alexandria SCAN"] = best_by(acc)
    return src


def matbench(root, name, prefix):
    d = json.load(gzip.open(root / f"data/{name}.json.gz"))
    nz = len(str(len(d["data"])))
    rows = {f"{prefix}-{i + 1:0{nz}d}": (c, y) for i, (c, y) in zip(d["index"], d["data"])}
    f0 = json.load(open(root / "data/matbench_v0.1_validation.json"))["splits"][name]["fold_0"]
    return [rows[m] for m in f0["train"]], [rows[m] for m in f0["test"]]


def fit(pairs):
    n = len(pairs); mx = sum(p for p, _ in pairs) / n; my = sum(y for _, y in pairs) / n
    vx = sum((p - mx) ** 2 for p, _ in pairs)
    a = sum((p - mx) * (y - my) for p, y in pairs) / vx if vx else 0
    return a, my - a * mx


def main(root):
    root = Path(root); E = root / "data/extra"
    src = load_sources(E, root)
    gtr, gte = matbench(root, "matbench_expt_gap", "mb-expt-gap")
    mtr, mte = matbench(root, "matbench_expt_is_metal", "mb-expt-is-metal")
    mp_keys = set(src["MP PBE (current)"])
    out = {"sources": {}}
    print(f"{'source':20s} {'unique':>7s} | test semis: cover  raw MAE  fit MAE (a,b) | no-MP-hint semis covered | test metals: cover  says 0 | is_metal test cover  BA")
    for name, tab in src.items():
        semis_tr = [(tab[key(c)], y) for c, y in gtr if y > 0 and key(c) in tab]
        a, b = fit(semis_tr) if len(semis_tr) > 10 else (1, 0)
        semis_te = [(tab[key(c)], y) for c, y in gte if y > 0 and key(c) in tab]
        n_semis = sum(1 for _, y in gte if y > 0)
        raw = sum(abs(p - y) for p, y in semis_te) / max(1, len(semis_te))
        fitm = sum(abs(max(0, a * p + b) - y) for p, y in semis_te) / max(1, len(semis_te))
        nomp = [c for c, y in gte if y > 0 and key(c) not in mp_keys]
        nomp_cov = sum(key(c) in tab for c in nomp)
        metals = [tab[key(c)] for c, y in gte if y == 0 and key(c) in tab]
        n_met = sum(1 for _, y in gte if y == 0)
        m_cov = [(tab[key(c)] <= 0.0, y) for c, y in mte if key(c) in tab]
        pos = sum(y for _, y in m_cov); neg = len(m_cov) - pos
        ba = 0.5 * (sum(p and y for p, y in m_cov) / pos + sum((not p) and (not y) for p, y in m_cov) / neg) if pos and neg else float("nan")
        r = {"unique_compositions": len(tab), "test_semis_covered": f"{len(semis_te)}/{n_semis}", "raw_mae": round(raw, 3),
             "fit": [round(a, 3), round(b, 3)], "fit_mae": round(fitm, 3), "noMP_semis_covered": f"{nomp_cov}/{len(nomp)}",
             "test_metals_covered": f"{len(metals)}/{n_met}", "metals_with_gap0": round(sum(m <= 0 for m in metals) / max(1, len(metals)), 3),
             "is_metal_test_covered": f"{len(m_cov)}/{len(mte)}", "is_metal_ba_gap0_rule": round(ba, 3)}
        out["sources"][name] = r
        print(f"{name:20s} {len(tab):7d} | {r['test_semis_covered']:>9s} {raw:7.3f} {fitm:7.3f} ({a:.2f},{b:.2f}) | {r['noMP_semis_covered']:>9s} | {r['test_metals_covered']:>9s} {r['metals_with_gap0']:6.2f} | {r['is_metal_test_covered']:>9s} {ba:.3f}")
    # union of better-than-PBE sources for the semiconductors without an MP hint
    better = ["JARVIS TBmBJ", "JARVIS HSE", "SNUMAT HSE", "Alexandria SCAN", "JARVIS OptB88vdW"]
    nomp = [c for c, y in gte if y > 0 and key(c) not in mp_keys]
    out["noMP_semis_covered_by_any_new_source"] = f"{sum(any(key(c) in src[s] for s in better) for c in nomp)}/{len(nomp)}"
    mpsemis = [c for c, y in gte if y > 0 and key(c) in mp_keys]
    out["MP_semis_with_TBmBJ_or_HSE"] = f"{sum(any(key(c) in src[s] for s in ['JARVIS TBmBJ','JARVIS HSE','SNUMAT HSE']) for c in mpsemis)}/{len(mpsemis)}"
    print("no-MP-hint test semiconductors covered by any new source:", out["noMP_semis_covered_by_any_new_source"])
    print("MP-hinted test semiconductors that also get a TBmBJ/HSE value:", out["MP_semis_with_TBmBJ_or_HSE"])

    # Dong & Cole: median measured gap per composition; agreement with Matbench where both exist; new compositions
    mb_keys = {key(c) for c, _ in gtr + gte} | {key(c) for c, _ in mtr + mte}
    mb_gap = {}
    for c, y in gtr + gte:
        mb_gap[key(c)] = y
    dc = {}
    n_rows = 0
    for r in csv.DictReader(open(E / "dong_cole/Bandpgap_database_v2/Bandgap.csv", encoding="utf-8", errors="replace")):
        n_rows += 1
        v = num(r.get("Value", "").strip("[]").split(",")[0]) if r.get("Value") else None
        if v is None or not (0 < v < 15):
            continue
        try:
            comp = ast.literal_eval(r["Composition"])
            if not isinstance(comp, dict) or not comp or not all(isinstance(x, (int, float)) for x in comp.values()):
                continue
            k = key_dict({str(el): float(x) for el, x in comp.items()})
        except Exception:  # noqa: BLE001
            continue
        dc.setdefault(k, []).append(v)
    med = {k: st.median(v) for k, v in dc.items()}
    both = [(med[k], mb_gap[k]) for k in med if k in mb_gap and mb_gap[k] > 0]
    agree = sum(abs(p - y) for p, y in both) / max(1, len(both))
    within = sum(abs(p - y) <= 0.3 for p, y in both) / max(1, len(both))
    new = [k for k in med if k not in mb_keys]
    multi = [k for k in new if len(dc[k]) >= 2]
    out["dong_cole"] = {"rows": n_rows, "compositions_with_gap": len(med), "overlap_with_matbench_semis": len(both),
                        "mae_vs_matbench_on_overlap": round(agree, 3), "share_within_0.3eV": round(within, 3),
                        "new_compositions_not_in_matbench": len(new), "new_with_2plus_reports": len(multi)}
    print("Dong & Cole:", json.dumps(out["dong_cole"]))
    (root / "runs/coverage_extra.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
