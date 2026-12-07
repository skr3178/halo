"""Smoothed teacher: a regression model from item facts to the teacher's target plan, so targets become a consistent
function of what the model can see (building, weather, day type, note) instead of one noisy search winner.

    cd <starter kit> && .venv/bin/python /media/skr/storage/kaggle/halo/buildops/smooth_teacher.py \
        --teacher scratch/buildops_data/teacher_closest0.85.jsonl --model rf --out scratch/buildops_data/smooth_rf_closest.jsonl

Writes a teacher-format row for every item (all splits): train items get out-of-fold predictions (5 folds grouped by
building, so a building's own targets never predict it), other splits get the full model's prediction. Fitting uses
train targets only. Evaluate with  baseline_plans.py --policy file --plans <out>;  train on it with
build_sft.py --teacher <out>.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402
from plan_space import KNOBS, clip_plan  # noqa: E402

NOTE_TYPES = ["fewer_people", "closed", "price_spike", "carbon_alert", "comfort_first"]
STATIONS = None
CONSTRUCTIONS = ["heavy_masonry", "medium_concrete", "light_steel_frame", "curtain_wall"]


def features(it: dict) -> list[float]:
    f, w = it["facts"], it["weather"]
    note = (it.get("note") or {}).get("type")
    hourly = w["hourly_c"]
    occ = hourly[int(f["occupied_from_h"]): int(f["occupied_to_h"]) + 1] or hourly
    x = [float(it["work_day"]), float(it["holiday"]), f["occupied_from_h"], f["occupied_to_h"],
         f["occupants_per_room"], f["floors"], f["floor_area_m2"] / 1000, f["rooms"], f["air_handlers"],
         statistics.mean(hourly), min(hourly), max(hourly), statistics.mean(occ), max(occ), min(occ),
         w.get("humidity_pct") or 0, w.get("wind_kmh") or 0,
         *f["occupied_band_k"], *f["unoccupied_band_k"]]
    x += [float(f["construction"] == c) for c in CONSTRUCTIONS]
    x += [float(note == n) for n in NOTE_TYPES]
    return x


LEAF = 5


def make_model(kind: str):
    if kind == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=LEAF, max_features=0.5, n_jobs=4, random_state=0)
    if kind == "gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.multioutput import MultiOutputRegressor
        return MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                                                  l2_regularization=1.0, random_state=0))
    raise ValueError(kind)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--model", choices=["rf", "gbm"], default="rf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--leaf", type=int, default=5)
    args = ap.parse_args()
    global LEAF
    LEAF = args.leaf
    items = {json.loads(l)["id"]: json.loads(l) for l in open(task.DATA / "items.jsonl")}
    teacher = {json.loads(l)["id"]: json.loads(l) for l in open(args.teacher)}
    knobs = list(KNOBS)
    train_ids = [i for i, t in teacher.items() if t["split"] == "train"]
    X = np.array([features(items[i]) for i in train_ids])
    Y = np.array([[teacher[i]["best_plan"][k] for k in knobs] for i in train_ids])
    groups = np.array([items[i]["building"] for i in train_ids])
    from sklearn.model_selection import GroupKFold
    oof = np.zeros_like(Y)
    for tr, te in GroupKFold(n_splits=5).split(X, Y, groups):
        m = make_model(args.model).fit(X[tr], Y[tr])
        oof[te] = m.predict(X[te])
    full = make_model(args.model).fit(X, Y)
    pred = {i: oof[n] for n, i in enumerate(train_ids)}
    others = [i for i in items if i not in pred]
    if others:
        P = full.predict(np.array([features(items[i]) for i in others]))
        pred.update({i: P[n] for n, i in enumerate(others)})
    r2 = 1 - ((oof - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    print("out-of-fold R^2 per knob:", {k: round(float(v), 2) for k, v in zip(knobs, r2)})
    with open(args.out, "w") as f:
        for i, p in pred.items():
            it = items[i]
            f.write(json.dumps({"id": i, "split": it["split"], "work_day": it["work_day"],
                                "best_plan": clip_plan(dict(zip(knobs, map(float, p))))}) + "\n")
    print(f"{len(pred)} items -> {args.out}")


if __name__ == "__main__":
    main()
