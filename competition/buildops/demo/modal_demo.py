"""Demo: pick one of the 193 test building-days, see the plan our model wrote and its simulated cost against the
building's default plan; or run the model live on that day.

Two Modal functions:
- `web` (CPU, cheap, fast start): serves index.html and demo_data.json (our recorded test run), and starts live runs.
- `Planner` (one L40S, sleeps after 3 idle minutes, at most one container): the final model in vLLM, launched with
  eval_command.py's launch line, plus the Smart Buildings simulator. A live run = one greedy request (the same prompt
  and settings as eval_command.py) and one simulated day; the default plan's day is the shipped result.

    modal run competition/buildops/demo/modal_demo.py --item "test/test_000/atlanta_1/2023-07-03"   # test the planner, no web
    modal deploy competition/buildops/demo/modal_demo.py                                        # public web endpoint
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
B = HERE.parent  # competition/buildops
THIRD_PARTY = B / "third_party"
if not THIRD_PARTY.exists():  # our working copy keeps third_party only in the repo
    THIRD_PARTY = B.parent / "HALO_competition" / "competition" / "buildops" / "third_party"
MODEL = os.environ.get("DEMO_MODEL", "/mnt/halo/checkpoints/buildops-blend90")
LIVE_RUNS_PER_HOUR = 40
LIVE_RUNS_PER_DAY = 30  # caps the GPU spend: at most ~30 short L40S wake-ups a day

app = modal.App("buildops-demo")
volume = modal.Volume.from_name("buildops-halo", version=2)
gpu_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("ln -sf $(command -v python3) /usr/local/bin/python",
                  'python3 -m pip install --break-system-packages "modal==1.7.0"')
    .env({"HF_HOME": "/mnt/halo/hf"})
    .add_local_dir(str(B), "/work/buildops",
                   ignore=[f"{d}/**" for d in ("runs", "results", "eval_data_prereg", "demo",
                                                 "third_party", "**/__pycache__")] + ["runs", "results", "demo"])
    .add_local_dir(str(THIRD_PARTY), "/work/buildops/third_party")
)
web_image = (
    modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]==0.115.6")
    .add_local_file(str(HERE / "index.html"), "/demo/index.html")
    .add_local_file(str(HERE / "demo_data.json"), "/demo/demo_data.json")
)
limits = modal.Dict.from_name("buildops-demo-limits", create_if_missing=True)


@app.cls(image=gpu_image, gpu="L40S", cpu=4, memory=16384, volumes={"/mnt/halo": volume}, timeout=600,
         scaledown_window=180, max_containers=1)
class Planner:
    @modal.enter()
    def start(self) -> None:
        from concurrent.futures import ProcessPoolExecutor
        sys.path.insert(0, "/work/buildops")
        import eval_command
        import judge_eval
        judge_eval.ensure_deps()
        judge_eval.setup_paths()
        self.items = {it["id"]: it for it in map(json.loads, open("/work/buildops/eval_data/items.jsonl"))}
        cmd = eval_command.launch_args(MODEL, 8000, None) + ["--served-model-name", "final"]
        self.server = subprocess.Popen(cmd, stdout=open("/tmp/vllm.log", "w"), stderr=subprocess.STDOUT)
        self.pool = ProcessPoolExecutor(2, initializer=judge_eval._init_worker)
        self.configs: dict[str, str] = {}
        import urllib.request
        t0 = time.time()
        while True:
            try:
                urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
                break
            except Exception:
                if self.server.poll() is not None or time.time() - t0 > 900:
                    raise RuntimeError("vLLM did not start: " + Path("/tmp/vllm.log").read_text()[-2000:])
                time.sleep(5)
        self.ready_s = round(time.time() - t0)

    def _config(self, it: dict) -> str:
        import judge_eval
        if it["scenario"] not in self.configs:
            split, building, preset = it["scenario"].split("/")
            spec = f"/work/buildops/eval_data/buildings/{split}/{building}.yaml"
            self.configs[it["scenario"]] = self.pool.submit(
                judge_eval._regen, (spec, preset, f"/tmp/scenarios/{split}")).result()
        return self.configs[it["scenario"]]

    @modal.method()
    def plan(self, item_id: str) -> dict:
        import eval_plans
        import judge_eval
        import task
        it = self.items[item_id]
        t0 = time.time()
        reply = eval_plans.ask("http://localhost:8000/v1", "final", it, 0, 0.0, 1.0, 1024, False)
        gen_s = round(time.time() - t0, 1)
        plan, info = task.parse_plan(reply.get("content"))
        out = {"id": item_id, "reply": reply.get("content"), "gen_s": gen_s, "valid": plan is not None,
               "default": it["default"], "server_ready_s": self.ready_s}
        if plan is None:
            return out
        t1 = time.time()
        r = self.pool.submit(judge_eval._simulate, (self._config(it), it["date"], plan, it.get("overrides"))).result()
        out["sim_s"] = round(time.time() - t1, 1)
        if "error" in r:
            out["error"] = r["error"]
            return out
        out.update({"plan": plan, "result": r, **task.score(r, it["default"])})
        return out


@app.function(image=web_image, scaledown_window=300, max_containers=2)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, JSONResponse

    api = FastAPI(docs_url=None, redoc_url=None)
    ids = {it["id"] for it in json.load(open("/demo/demo_data.json"))["items"]}

    @api.get("/")
    def index():
        return FileResponse("/demo/index.html", media_type="text/html")

    @api.get("/demo_data.json")
    def data():
        return FileResponse("/demo/demo_data.json", media_type="application/json")

    @api.post("/api/live")
    async def live(item_id: str):
        if item_id not in ids:
            raise HTTPException(404, "unknown building-day")
        hour = time.strftime("%Y%m%d%H", time.gmtime())
        day = "day" + hour[:8]
        used, used_day = (await limits.get.aio(hour)) or 0, (await limits.get.aio(day)) or 0
        if used >= LIVE_RUNS_PER_HOUR or used_day >= LIVE_RUNS_PER_DAY:
            raise HTTPException(429, "live-run limit reached for now; the recorded result is shown instead")
        await limits.put.aio(hour, used + 1)
        await limits.put.aio(day, used_day + 1)
        call = await Planner().plan.spawn.aio(item_id)
        return {"call_id": call.object_id}

    @api.get("/api/live/{call_id}")
    async def result(call_id: str):
        try:
            res = await modal.FunctionCall.from_id(call_id).get.aio(timeout=0)
        except TimeoutError:
            return JSONResponse({"status": "running"})
        except Exception as e:
            return JSONResponse({"status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        return JSONResponse({"status": "done", "result": res})

    return api


@app.local_entrypoint()
def main(item: str = "test/test_000/atlanta_1/2023-07-03"):
    t0 = time.time()
    r = Planner().plan.remote(item)
    print(json.dumps({k: v for k, v in r.items() if k != "reply"}, indent=1)[:2500])
    print("wall", round(time.time() - t0), "s")
