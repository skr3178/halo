"""Generate fresh MultiUAV-Plat sessions + tasks with the repo's own generators (10 Dec 2026).

Mirrors the official benchmark's 15 session configs (3 task types x 5 tiers, same drone/target/obstacle counts,
1024x768 area, 20 template tasks per session) but with new random maps and new template draws, so training data
never touches the official 75 sessions. Uses the controller's RandomSessionGenerator, built-in task templates
(TaskTemplateManager with an empty user-template dir) and auto_create_tasks_for_session, through a running
simulator server, then saves each session file the way the Session Manager does (GET /sessions/{id}/data).

    python gen_sessions.py --server http://127.0.0.1:8000 --per_config 2 --start 11 --seed 1 --out /work/gen
"""
import argparse
import json
import os
import random
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = os.environ.get("MUAV_ROOT", "/opt/MultiUAV-Plat")
sys.path.insert(0, ROOT + "/controller")
ADMIN = "admin_key_for_the_controller_only_12"

# app_settings imports tkinter (GUI dialogs); the generators only need these four names.
_stub = types.ModuleType("app_settings")
_stub.get_settings = lambda: {}
_stub.resolve_api_key = lambda k=None: (str(k).strip() if k and str(k).strip() else ADMIN)
_stub.DEFAULT_TEMPLATE_PATH = "./templates"
_stub.DEFAULT_API_KEY = ADMIN
sys.modules["app_settings"] = _stub

from api_server import APIServer  # noqa: E402
from random_session_generator import RandomSessionGenerator  # noqa: E402
from task_auto_generator import auto_create_tasks_for_session  # noqa: E402
from task_template_manager import TaskTemplateManager  # noqa: E402
from utils import save_session_to_file  # noqa: E402

# (drones, targets, obstacles) per (task type, tier), read off the official benchmark files
CONFIGS = {
    ("area_assignment_and_patrol", "Easy"): (5, 3, 6), ("area_assignment_and_patrol", "Intermediate"): (8, 5, 10),
    ("area_assignment_and_patrol", "Moderate"): (10, 6, 20), ("area_assignment_and_patrol", "Hard"): (20, 10, 30),
    ("area_assignment_and_patrol", "Extreme"): (30, 20, 100),
    ("area_search", "Easy"): (3, 3, 6), ("area_search", "Intermediate"): (5, 5, 10),
    ("area_search", "Moderate"): (8, 6, 20), ("area_search", "Hard"): (10, 10, 30),
    ("area_search", "Extreme"): (20, 15, 100),
    ("target_assignment", "Easy"): (5, 3, 6), ("target_assignment", "Intermediate"): (10, 8, 10),
    ("target_assignment", "Moderate"): (15, 20, 20), ("target_assignment", "Hard"): (20, 30, 30),
    ("target_assignment", "Extreme"): (30, 100, 100),
}
TYPE_NAME = {"area_assignment_and_patrol": "Area Assignment and Patrol", "area_search": "Area Search",
             "target_assignment": "Target Assignment"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--per_config", type=int, default=1)
    ap.add_argument("--start", type=int, default=11, help="first session number (official ones are 1-5)")
    ap.add_argument("--tasks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tiers", default="Easy,Intermediate,Moderate,Hard,Extreme")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    api = APIServer(base_url=a.server)
    api.api_base_url = a.server
    tm = TaskTemplateManager(template_dir=tempfile.mkdtemp())  # built-in templates only
    gen = RandomSessionGenerator()
    tiers = a.tiers.split(",")
    made = []
    for ci, ((ttype, tier), (nd, nt, no)) in enumerate(sorted(CONFIGS.items())):
        if tier not in tiers:
            continue
        for k in range(a.start, a.start + a.per_config):
            name = f"{TYPE_NAME[ttype]} {tier} {k}"
            random.seed(a.seed * 100003 + ci * 1009 + k)
            data = gen.generate_session_data(drone_count=nd, target_count=nt, obstacle_count=no, area_width=1024.0,
                                             area_height=768.0, task_type=ttype)
            req = {"name": name, "with_examples": False, "creator": "multi-uav-plat", "canvas_width": 1024.0,
                   "canvas_height": 768.0, "task_type": ttype,
                   "description": gen.generate_session_description(
                       name=name, area_width=1024.0, area_height=768.0, task_type=ttype, populate_random=True,
                       drone_count=nd, target_count=nt, obstacle_count=no, with_examples=False),
                   "drones": data["drones"], "targets": data["targets"], "obstacles": data["obstacles"],
                   "environment": gen.generate_environment_payload(name)}
            res = api.api_new_session(req)
            if not res:
                print(f"FAILED to create {name}", flush=True)
                continue
            sid = res.get("id")
            api.api_set_session_as_current(sid)
            for _ in range(60):  # wait for entities to appear, as the Session Manager does
                sd = api.api_get_session_data(sid) or {}
                if (len(sd.get("drones") or []), len(sd.get("targets") or []), len(sd.get("obstacles") or [])) == \
                        (len(data["drones"]), len(data["targets"]), len(data["obstacles"])):
                    break
                time.sleep(0.5)
            r = auto_create_tasks_for_session(api_server=api, template_manager=tm, session_id=sid, session_data=sd,
                                              session_name=name, session_task_type=ttype, task_count=a.tasks,
                                              username="multi-uav-plat", rng=random.Random(a.seed * 7919 + ci * 31 + k))
            full = api.api_get_session_data(sid)
            fn = out / f"{name.replace(' ', '_')}_{sid}.json"
            save_session_to_file(full, target_filepath=fn)
            saved = json.load(open(fn))
            made.append({"file": fn.name, "type": ttype, "tier": tier, "drones": len(saved.get("drones") or []),
                         "targets": len(saved.get("targets") or []), "obstacles": len(saved.get("obstacles") or []),
                         "tasks": len(saved.get("tasks") or []), "created": r.created_count})
            print(json.dumps(made[-1]), flush=True)
    (out / "_index.json").write_text(json.dumps(made, indent=1))


if __name__ == "__main__":
    main()
