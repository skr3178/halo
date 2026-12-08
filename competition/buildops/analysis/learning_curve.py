"""Learning curve of the smoother over the number of train buildings (8 Dec; TODO 'More training buildings').

Fits the round-3 smoother (RF, leaf 5, labels teacher_refine3) on a random 25/50/75% of the 48 train buildings
(2 subsets each) and writes dev plans in teacher format. Score each with baseline_plans.py --policy file.
The 100% point is the existing run buildops/runs/eval/smooth_rf5_refine3_dev.
"""
import json, random, sys
from pathlib import Path
import numpy as np
H = Path("/media/skr/storage/kaggle/halo")
sys.path.insert(0, str(H / "buildops"))
import task, smooth_teacher as st
from plan_space import KNOBS, clip_plan
items = {json.loads(l)["id"]: json.loads(l) for l in open(task.DATA / "items.jsonl")}
teacher = {json.loads(l)["id"]: json.loads(l) for l in open(H / "scratch/buildops_data/teacher_refine3.jsonl")}
knobs = list(KNOBS)
train = [i for i, t in teacher.items() if t["split"] == "train"]
blds = sorted({items[i]["building"] for i in train})
dev = [i for i, it in items.items() if it["split"] == "dev"]
Xd = np.array([st.features(items[i]) for i in dev])
out = H / "buildops/runs/learning_curve"
for frac in (0.25, 0.5, 0.75):
    for seed in (0, 1):
        keep = set(random.Random(seed).sample(blds, round(frac * len(blds))))
        ids = [i for i in train if items[i]["building"] in keep]
        X = np.array([st.features(items[i]) for i in ids]); Y = np.array([[teacher[i]["best_plan"][k] for k in knobs] for i in ids])
        P = st.make_model("rf").fit(X, Y).predict(Xd)
        f = out / f"plans_f{int(frac*100)}_s{seed}.jsonl"
        with open(f, "w") as fo:
            for i, p in zip(dev, P):
                fo.write(json.dumps({"id": i, "split": "dev", "best_plan": clip_plan(dict(zip(knobs, map(float, p))))}) + "\n")
        print(f"{f.name}: {len(keep)} buildings, {len(ids)} train items")
