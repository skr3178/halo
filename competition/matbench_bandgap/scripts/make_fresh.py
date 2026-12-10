"""Fresh-item generator for the Halo Matbench entry: draws new band-gap eval items from the held-out literature pool.

    python3 -I scripts/make_fresh.py --pool sft_v3/blind_expt_gap.jsonl --seed 1 --n 150 --out fresh_seed1.jsonl

The pool (blind_expt_gap.jsonl, written by build_v2.py --holdout) holds 451 Dong & Cole (2022) compositions that two
papers report within 0.3 eV of each other, that are absent from Matbench (every task) and from Zhuo et al.'s raw
compilation, and that were never used for training or as a prompt neighbour. Each item is already a full prompt
(formula, four computed-gap hints, 10 nearest training compounds), so a draw needs no other data. Different seeds
give different, overlapping draws; --n 0 returns the whole pool. Labels are the median of the two papers' values.
Score the replies with scripts/score_sft.py (band-gap MAE, unparseable = 0 eV).
"""
import argparse
import json
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.pool)]
    pick = rows if a.n <= 0 or a.n >= len(rows) else random.Random(a.seed).sample(rows, a.n)
    with open(a.out, "w") as fh:
        for r in pick:
            fh.write(json.dumps(r) + "\n")
    print(f"{len(pick)} items from a pool of {len(rows)} -> {a.out}")


if __name__ == "__main__":
    main()
