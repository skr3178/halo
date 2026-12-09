"""Build demo/demo_data.json: the 193 test building-days (eval_data/items.jsonl) with our recorded results.

Recorded results = the final evaluation's seed-0 runs (results/final_eval/{final,base}_test_greedy_s0/rows.jsonl).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = HERE.parent
sys.path.insert(0, str(B))
from plan_space import DEFAULT_PLAN  # noqa: E402

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else B / "results" / "final_eval"


def rows(name):
    return {r["id"]: r for r in map(json.loads, open(RES / name / "rows.jsonl"))}


final, base = rows("final_test_greedy_s0"), rows("base_test_greedy_s0")
items = []
for it in map(json.loads, open(B / "eval_data" / "items.jsonl")):
    f, b = final[it["id"]], base[it["id"]]
    items.append({
        "id": it["id"], "building": it["building"], "station": it["station"], "date": it["date"],
        "weekday": it["weekday"], "work_day": it["work_day"], "holiday": it["holiday"],
        "note": (it.get("note") or {}).get("text"), "facts": it["facts"], "weather": it["weather"],
        "default": it["default"],
        "final": {"plan": f["plan"], "cost": f["cost"], "savings": f["savings"], "unsafe": f["unsafe"],
                  "min_zone_k": f["min_zone_k"]},
        "base": {"plan": b["plan"], "savings": b["savings"], "unsafe": b["unsafe"]},
    })
json.dump({"default_plan": DEFAULT_PLAN, "items": items}, open(HERE / "demo_data.json", "w"), separators=(",", ":"))
print(len(items), "items,", round((HERE / "demo_data.json").stat().st_size / 1024), "KB")
