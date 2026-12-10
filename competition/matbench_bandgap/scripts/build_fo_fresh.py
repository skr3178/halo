"""Formula-only prompts (the Matbench submission's format, split 0) for the literature fresh and blind items, so the
untrained model and the shipped formula-only model can be scored on the same new compounds as the Halo model.

    python3 -I scripts/build_fo_fresh.py ROOT SRC_DIR OUT_DIR      # e.g. . sft_v3 sft_fo

Items (ids, compositions, targets) are read from SRC_DIR/{fresh,blind}_expt_gap.jsonl (written by build_v2.py
--holdout). Neighbours: the 10 nearest split-0 expt_gap training compositions, exactly as the submission's
build_data.py picks them for its test prompts (same pool, same tie order, same question).
"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "submission/matbench_v0.1_gpt-oss-20b_LoRA_kNN"))
import build_data as bd  # noqa: E402


def main(src, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / "data"
    splits = json.load(open(data_dir / "matbench_v0.1_validation.json"))["splits"]
    data = {t: bd.load(data_dir, t, 0, splits) for t in ("expt_gap", "expt_is_metal")}
    all_test = {bd.key(c) for t in data for _, c, _ in data[t]["test"]}

    def is_val(c):
        import hashlib
        return bd.key(c) not in all_test and int(hashlib.sha256(json.dumps(bd.key(c)).encode()).hexdigest(), 16) % 10 == 0

    tr = [r for r in data["expt_gap"]["train"] if bd.key(r[1]) not in all_test]
    tr = [r for r in tr if not is_val(r[1])]
    pool = [(m, c, y, bd.parse_formula(c)) for m, c, y in tr]
    fmt = bd.TASKS["expt_gap"][3]
    n = {}
    for split in ("fresh", "blind"):
        f = src / f"{split}_expt_gap.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(line) for line in open(f)]
        with open(out / f"{split}_expt_gap.jsonl", "w") as fh:
            for r in rows:
                c = r["composition"]
                p = bd.parse_formula(c)
                nb = sorted(pool, key=lambda q: (bd.l1(p, q[3]), q[0]))[:bd.K]
                ex = "\n".join(f"{nc}: {fmt(ny)}" for _, nc, ny, _ in reversed(nb))
                user = (f"Composition: {c}\nMeasured values for similar compounds:\n{ex}\n\n"
                        f"{bd.TASKS['expt_gap'][2].format(c=c)}")
                fh.write(json.dumps({"id": r["id"], "composition": c, "target": r["target"], "messages": [
                    {"role": "system", "content": bd.SYSTEM}, {"role": "user", "content": user}]}) + "\n")
        n[split] = len(rows)
    print(json.dumps({"pool": len(pool), **n}))


if __name__ == "__main__":
    main(sys.argv[2], sys.argv[3])
