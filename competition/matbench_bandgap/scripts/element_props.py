"""Periodic-table properties for every element in the Matbench formula tasks, from pymatgen (run in .venv-matbench).

    .venv-matbench/bin/python -I scripts/element_props.py ROOT  -> ROOT/data/element_props.json

X = Pauling electronegativity; atomic_radius in Å; row, group; nvalence = electrons beyond the preceding noble-gas
core (Magpie's NValence convention: d10 counts for Zn). Missing values (e.g. no electronegativity for He) stay null.
"""
import gzip
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prep import parse_formula  # noqa: E402
from pymatgen.core import Element  # noqa: E402

NOBLE = [0, 2, 10, 18, 36, 54, 86, 118]
root = Path(sys.argv[1])
els = set()
for n in ("matbench_expt_gap", "matbench_expt_is_metal", "matbench_glass", "matbench_steels"):
    for c, _ in json.load(gzip.open(root / f"data/{n}.json.gz"))["data"]:
        els |= set(parse_formula(c))
out = {}
for s in sorted(els):
    e = Element(s)
    z = e.Z
    core = max(n for n in NOBLE if n < z) if z > 2 else 0

    def clean(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return None if math.isnan(v) or v == 0 else round(v, 4)
    out[s] = {"Z": z, "X": clean(e.X), "atomic_radius": clean(e.atomic_radius), "row": e.row, "group": e.group,
              "nvalence": z - core}
(root / "data/element_props.json").write_text(json.dumps(out, indent=0))
print(len(out), "elements;", {k: out[k] for k in ("O", "Fe", "Zn", "Ce")})
