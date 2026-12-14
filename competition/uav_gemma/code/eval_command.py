"""eval_command: score one model, one seed, on MultiUAV-Plat drone missions (ft-gemma UAV entry, 10 Dec 2026).

Run in Halo's vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1) on one GPU (L40S 48 GB or larger):

    python3 competition/uav_gemma/code/eval_command.py --model google/gemma-4-E4B-it --seed 0          # base
    python3 competition/uav_gemma/code/eval_command.py --model sangramrout/gemma-4-E4B-uav-lora --seed 0  # ours

--model is a HF id or a folder. If it holds a LoRA adapter (adapter_config.json), vLLM serves the adapter's base
model with the adapter on top. --split heldout (default) runs the fixed list eval_data/heldout_tasks.json: 108 tasks
from the official MultiUAV-Plat benchmark sessions, which training never used. --split fresh first generates new
sessions with the simulator's own generators (gen_sessions.py, new seed per --seed) and draws tasks with the same
quotas (eval_data/pool_quotas.json). --general also runs the general-skills check (GSM8K, IFEval) on the same server.

Each task: a fresh simulator session, the Agent4Drone tool agent (LangChain) driving the drones through the model,
then the task's own hidden checks (execution_check_apis) graded by the simulator. A task passes when every check
passes. Sampling: the agent's default temperature 0.1; --seed goes with every request.

Setup downloads the simulator at a pinned commit (GPL-3.0, github.com/zhangsheng93/MultiUAV-Plat 1794e45) and makes
two small venvs with uv (simulator server; agent). About 5 min, plus the model download. Needs no token unless the
model is gated (Gemma needs its licence accepted: set HF_TOKEN). Uploads nothing. Writes only under --out and --opt.
Results: <out>/eval_summary.json (headline: pass_rate) and <out>/teacher/s*/results.jsonl (one row per task).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=["heldout", "fresh"], default="heldout")
    ap.add_argument("--stacks", type=int, default=8, help="parallel simulator+agent stacks")
    ap.add_argument("--limit", type=int, default=0, help="only the first N tasks (smoke test)")
    ap.add_argument("--tasks_json", default=None,
                    help="heldout only: grade this task list (relative to this folder) instead of all 108")
    ap.add_argument("--timeout", type=int, default=420, help="seconds per task")
    ap.add_argument("--general", action="store_true", help="also run the GSM8K + IFEval general-skills check")
    ap.add_argument("--max_model_len", type=int, default=65536)
    ap.add_argument("--out", default=None)
    ap.add_argument("--opt", default="/tmp/uav_opt", help="where the simulator and venvs go")
    ap.add_argument("--upload_run", default=None, help="(our HF Jobs only) push results to the private data repo")
    a = ap.parse_args()

    base, adapter = a.model, None
    cfgf = Path(a.model) / "adapter_config.json"
    if not cfgf.exists() and not Path(a.model).exists():
        try:
            from huggingface_hub import hf_hub_download
            cfgf = Path(hf_hub_download(a.model, "adapter_config.json"))
        except Exception:  # noqa: BLE001  (no adapter_config.json: a full model)
            cfgf = None
    if cfgf and Path(cfgf).exists():
        adapter, base = a.model, json.load(open(cfgf))["base_model_name_or_path"]
    served = "uav" if adapter else "base"
    name = f"{'adapter' if adapter else 'base'}_{a.split}_s{a.seed}"
    out = Path(a.out or f"/tmp/uav_eval/{name}")
    out.mkdir(parents=True, exist_ok=True)

    quotas = json.load(open(HERE / "eval_data" / "pool_quotas.json"))
    tasks_file = a.tasks_json or "eval_data/heldout_tasks.json"
    if a.limit and a.split == "heldout":
        import random
        rows = json.load(open(HERE / tasks_file))
        random.Random(0).shuffle(rows)
        (out / "tasks_limited.json").write_text(json.dumps(rows[: a.limit]))
        tasks_file = str(out / "tasks_limited.json")
    cfg = {"run": a.upload_run or name, "timeout": a.timeout, "seed": a.seed,
           "vllm": {"model": base, "max_len": a.max_model_len, "max_num_seqs": 16,
                    "args": ["--tool-call-parser", "gemma4"], "max_lora_rank": 16,
                    "adapters": {"uav": adapter} if adapter else {}},
           "eval_command": {"model": a.model, "base": base, "adapter": adapter, "split": a.split, "seed": a.seed}}
    if a.split == "heldout":
        cfg["stacks"] = [{"teacher": served, "tasks": f"{tasks_file}@{i}/{a.stacks}", "sessions": "bench"}
                         for i in range(a.stacks)]
    else:  # new sessions from the simulator's generators: session numbers 91+ and generator seed 500 + seed
        cfg["gen"] = {"per_config": 1, "start": 91, "seed": 500 + a.seed}
        cfg["pool"] = dict(quotas, seed=quotas["seed"] + a.seed)
        cfg["stacks"] = [{"teacher": served, "tasks": f"pool:{i}/{a.stacks}", "sessions": "gen"}
                         for i in range(a.stacks)]
    if a.general:
        cfg["general"] = {"models": [served], "gsm_n": 300, "data": str(HERE / "general_data")}
    os.environ.update({"JOB_CFG": json.dumps(cfg), "UAV_SRC": str(HERE), "UAV_OUT": str(out), "UAV_OPT": a.opt,
                       "UAV_WORK": str(out.parent / "_work"), "UAV_UPLOAD": "1" if a.upload_run else "0"})
    Path(a.opt).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(HERE))
    t0 = time.time()
    import hfjob_uav  # noqa: E402  (reads JOB_CFG and the paths above at import)
    hfjob_uav.main()
    summary = summarize(out, cfg, time.time() - t0)
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("model", "split", "seed", "tasks", "passed", "pass_rate",
                                              "check_rate", "median_calls")}))
    if a.upload_run:
        hfjob_uav.upload(final=True)


def summarize(out, cfg, seconds):
    rows, calls = [], {}
    for d in sorted((out / "teacher").glob("s*")):
        if (d / "results.jsonl").exists():
            rows += [json.loads(x) for x in open(d / "results.jsonl")]
        if (d / "calls.jsonl").exists():
            for x in open(d / "calls.jsonl"):
                c = json.loads(x)
                calls[(d.name, c.get("tag"))] = calls.get((d.name, c.get("tag")), 0) + 1
    n = len(rows)
    by = {}
    for r in rows:
        for k in (r.get("difficulty"), "tier:" + next((t for t in ("Easy", "Intermediate", "Moderate", "Hard", "Extreme")
                                                       if f"_{t}_" in r.get("session", "")), "?")):
            b = by.setdefault(k, [0, 0])
            b[0] += bool(r.get("passed"))
            b[1] += 1
    per_task = sorted(calls.values())
    gen = out / "general" / "summary.json"
    return {"model": cfg["eval_command"]["model"], "base": cfg["eval_command"]["base"],
            "adapter": cfg["eval_command"]["adapter"], "split": cfg["eval_command"]["split"],
            "seed": cfg["seed"], "tasks": n, "passed": sum(bool(r.get("passed")) for r in rows),
            "pass_rate": round(sum(bool(r.get("passed")) for r in rows) / n, 4) if n else None,
            "check_rate": round(sum(r.get("checks_passed") or 0 for r in rows) /
                                max(1, sum(r.get("checks_total") or 0 for r in rows)), 4),
            "timeouts": sum(r.get("agent_status") == "timeout" for r in rows),
            "harness_errors": sum("harness_error" in r for r in rows),
            "median_calls": per_task[len(per_task) // 2] if per_task else None,
            "by_group": {k: {"passed": v[0], "tasks": v[1]} for k, v in sorted(by.items(), key=str)},
            "general": json.load(open(gen)) if gen.exists() else None,
            "minutes": round(seconds / 60, 1)}


if __name__ == "__main__":
    main()
