"""The evaluation the judges run: one command, any OpenAI-compatible server (vLLM), one seed per run.

    python buildops/judge_eval.py --base_url http://localhost:8000/v1 --model <served model> --seed 0 --out <dir>

What it does:
1. Regenerates every scenario of the evaluation set from its building spec with the starter kit's generator
   (bit-identical to the scenarios the results were computed on), into <out>/scenarios.
2. Asks the model for each item's plan (reasoning off by default: --thinking turns it on).
3. Simulates each plan's day in the official simulator, in parallel worker processes.
4. Scores it against the default plan's day (shipped with the item; --recompute_defaults simulates it too).
Writes <out>/rows.jsonl and <out>/summary.json and prints the summary. The headline is mean_savings over all items.

Dependencies: Halo's images lack some of the simulator's packages (the vLLM image lacks pandas, scipy and more). At
start, it installs only what is missing, pinned to the starter kit's versions, into a separate folder (BUILDOPS_DEPS_DIR,
default <tmp>/buildops_eval_deps). The image itself is not changed. The judges allow this: "A pinned pip install at the
start of the command counts as a patched image" (Discord FAQ, Post-training evaluation). Offline, it falls back to
the copies shipped in halo_image/. The stand-ins in halo_image/shims (see halo_image/README.md) are used for OpenCV
(always: checked identical to the kit's OpenCV) and, when the image has no working numba, for numba (identical
results, about 3x slower).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _find_kit() -> Path:
    """The Smart Buildings starter kit: $BUILDOPS_KIT, else the copy vendored in this repo, else our local clone."""
    if os.environ.get("BUILDOPS_KIT"):
        return Path(os.environ["BUILDOPS_KIT"])
    vendored = HERE / "third_party" / "starter-kit"
    if (vendored / "smart_buildings").exists():
        return vendored
    return Path("/media/skr/storage/kaggle/neurips-2026-smart-buildings/starter-kit")


KIT = _find_kit()
os.environ["BUILDOPS_KIT"] = str(KIT)  # task.py reads it too

# What the simulator imports, pinned to the starter kit's versions. Installed only when the image lacks it.
EVAL_DEPS = {
    "pandas": "pandas==2.3.3", "scipy": "scipy==1.16.3", "sklearn": "scikit-learn==1.6.1",
    "joblib": "joblib==1.5.3", "threadpoolctl": "threadpoolctl==3.6.0", "absl": "absl-py==1.4.0",
    "gin": "gin-config==0.5.0", "gymnasium": "gymnasium==1.2.0", "farama_notifications": "farama-notifications==0.0.6",
    "cloudpickle": "cloudpickle==3.1.2", "holidays": "holidays==0.95", "dateutil": "python-dateutil==2.9.0.post0",
    "pytz": "pytz==2025.2", "tzdata": "tzdata==2026.3", "six": "six==1.17.0",
    "typing_extensions": "typing_extensions==4.16.0",
}
NUMBA_DEPS = ["numba==0.65.0", "llvmlite==0.47.0"]  # only if the image has no working numba
DEPS_DIR = Path(os.environ.get("BUILDOPS_DEPS_DIR", Path(tempfile.gettempdir()) / "buildops_eval_deps"))
SHIMS = HERE / "halo_image" / "shims"
SHIPPED = HERE / "halo_image" / "site_packages"


def _probe() -> dict:
    """In a fresh interpreter with DEPS_DIR on the path: which modules are missing, and does numba's njit work."""
    code = ("import importlib.util as u, json\n"
            "miss = [m for m in %r if u.find_spec(m) is None]\n"
            "try:\n    from numba import njit; ok = True\nexcept Exception:\n    ok = False\n"
            "print(json.dumps({'missing': miss, 'njit': ok}))") % (list(EVAL_DEPS) + ["matplotlib", "seaborn", "plotly"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in [str(DEPS_DIR), os.environ.get("PYTHONPATH", "")] if p))
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def ensure_deps() -> dict:
    """Pinned pip install of whatever the simulator needs and the image lacks, into DEPS_DIR. Returns a log entry."""
    t0 = time.time()
    state = _probe()
    want = [EVAL_DEPS[m] for m in state["missing"] if m in EVAL_DEPS]
    if not state["njit"] and not (DEPS_DIR / "numba").exists():
        want += NUMBA_DEPS
    log = {"installed": want, "pip_ok": True}
    if want:
        DEPS_DIR.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(DEPS_DIR), "--upgrade",
                            "--disable-pip-version-check", "--no-input", "-q", *want], capture_output=True, text=True)
        log["pip_ok"] = r.returncode == 0
        if r.returncode != 0:
            log["pip_error"] = r.stderr[-800:]
            print("pip install failed, falling back to the copies shipped in halo_image/:\n" + r.stderr[-800:],
                  file=sys.stderr)
    log["setup_s"] = round(time.time() - t0, 1)
    return log


def setup_paths() -> None:
    """Put the installed packages, the needed stand-ins, the kit and this folder on the path (workers inherit it)."""
    if os.environ.get("BUILDOPS_PATHS"):
        extra = os.environ["BUILDOPS_PATHS"].split(os.pathsep)
    else:
        state = _probe()
        shims = ["cv2"] + [m for m in ("matplotlib", "seaborn", "plotly") if m in state["missing"]]
        if not state["njit"]:
            shims.append("numba")
        shim_dir = Path(tempfile.mkdtemp(prefix="buildops_shims_"))
        for m in shims:
            src = SHIMS / m if (SHIMS / m).is_dir() else SHIMS / f"{m}.py"
            (shim_dir / src.name).symlink_to(src)
        extra = [str(shim_dir)] + ([str(DEPS_DIR)] if DEPS_DIR.exists() else [])
        if "gin" in state["missing"]:  # pip failed or offline: the shipped pure-Python copies
            extra.append(str(SHIPPED))
        extra += [str(KIT), str(HERE)]
        os.environ["BUILDOPS_PATHS"] = os.pathsep.join(extra)
        os.environ["BUILDOPS_SHIMS_USED"] = ",".join(shims)
    for p in reversed(extra):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["PYTHONPATH"] = os.pathsep.join(extra + [os.environ.get("PYTHONPATH", "")])


def _regen(args: tuple) -> str:
    spec, preset, out_base = args
    setup_paths()
    os.chdir(KIT)
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config, load_scenario_from_parts)
    cfg = load_scenario_from_parts(spec, preset, output_base_dir=out_base)
    generate_scenario_from_config(cfg)
    return str(Path(out_base) / Path(spec).stem / preset / "config.gin")


def _init_worker() -> None:
    setup_paths()
    os.chdir(KIT)


def _simulate(args: tuple) -> dict:
    config, date, plan, overrides = args
    from day_sim import run_day
    try:
        return run_day(config, date, plan, overrides or None)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:300]}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(HERE / "eval_data"))
    ap.add_argument("--splits", nargs="+", default=None, help="default: every split in the data file")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--sim_workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--recompute_defaults", action="store_true")
    ap.add_argument("--no_install", action="store_true", help="never pip install; use the shipped copies if needed")
    ap.add_argument("--candidates", type=int, default=1,
                    help="K plans per item; also report best-of-K checked in the simulator (default kept if none beats it)")
    args = ap.parse_args()
    deps = {"installed": [], "setup_s": 0.0} if args.no_install else ensure_deps()
    setup_paths()
    deps["stand_ins"] = os.environ.get("BUILDOPS_SHIMS_USED", "")
    print("setup:", json.dumps(deps), flush=True)
    import eval_plans
    import task
    from plan_space import DEFAULT_PLAN, clip_plan

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data).resolve()
    items = [json.loads(l) for l in open(data / "items.jsonl")]
    if not args.splits:
        args.splits = sorted({it["split"] for it in items})
    items = [it for it in items if it["split"] in args.splits]
    if args.limit:
        items = items[: args.limit]

    t0 = time.time()
    scen = {}
    for it in items:
        split, building, preset = it["scenario"].split("/")
        scen[it["scenario"]] = (str(data / "buildings" / split / f"{building}.yaml"), preset, str(out / "scenarios" / split))
    with ProcessPoolExecutor(min(args.sim_workers, 16)) as ex:
        configs = dict(zip(scen, ex.map(_regen, scen.values())))
    for it in items:
        it["config"] = configs[it["scenario"]]
    regen_s = time.time() - t0

    t0 = time.time()
    K = max(1, args.candidates)
    reqs = [(i, j) for i in range(len(items)) for j in range(K)]
    with ThreadPoolExecutor(args.concurrency) as ex:
        flat = list(ex.map(lambda p: eval_plans.ask(args.base_url, args.model, items[p[0]],
                                                    args.seed * 100_003 + p[0] + p[1] * 7_919, args.temperature,
                                                    args.top_p, args.max_tokens, args.thinking), reqs))
    gen_s = time.time() - t0
    cand_replies = [flat[i * K:(i + 1) * K] for i in range(len(items))]
    cand_parsed = [[task.parse_plan(r.get("content")) for r in rs] for rs in cand_replies]
    replies = [rs[0] for rs in cand_replies]
    parsed = [ps[0] for ps in cand_parsed]

    default_plan = clip_plan(DEFAULT_PLAN)
    jobs, owners = [], []
    for i, it in enumerate(items):
        seen = set()
        for plan, _ in cand_parsed[i]:
            key = eval_plans.plan_key(plan) if plan is not None else None
            if plan is not None and key != eval_plans.DEFAULT_KEY and key not in seen:
                seen.add(key)
                jobs.append((it["config"], it["date"], plan, it.get("overrides"))); owners.append(("plan", (i, key)))
        if args.recompute_defaults or not it.get("default"):
            jobs.append((it["config"], it["date"], default_plan, it.get("overrides"))); owners.append(("default", i))
    t0 = time.time()
    with ProcessPoolExecutor(args.sim_workers, initializer=_init_worker) as ex:
        sims = list(ex.map(_simulate, jobs))
    sim_s = time.time() - t0
    plan_res, def_res = {}, {i: it["default"] for i, it in enumerate(items) if it.get("default")}
    for (kind, key), r in zip(owners, sims):
        (plan_res if kind == "plan" else def_res)[key] = r

    rows, bok_rows = [], []
    for i, (it, reply, (plan, info)) in enumerate(zip(items, replies, parsed)):
        d = def_res[i]
        r = plan_res.get((i, eval_plans.plan_key(plan)), d) if plan is not None else d
        if "error" in r:
            r, info = d, dict(info, sim_error=True)
        row = {"id": it["id"], "split": it["split"], "work_day": it["work_day"],
               "note": (it.get("note") or {}).get("type"), **info, "plan": plan, "cost": r["cost"],
               "default_cost": d["cost"], "min_zone_k": r["min_zone_k"], **task.score(r, d), "reply": reply}
        if K > 1:
            # Best of K, as an operator would pick it: simulate every candidate, keep the cheapest one that is not
            # unsafe, and keep the default plan if none beats it.
            options = [(d, None)]
            for p, _ in cand_parsed[i]:
                res = plan_res.get((i, eval_plans.plan_key(p))) if p is not None else None
                if res is not None and "error" not in res and not task.is_unsafe(res, d):
                    options.append((res, p))
            best, best_plan = min(options, key=lambda o: o[0]["cost"])
            row["candidates"] = [p for p, _ in cand_parsed[i]]
            row["best_of_k"] = {"plan": best_plan, "cost": best["cost"], **task.score(best, d)}
            bok_rows.append({**row, **row["best_of_k"], "plan": best_plan, "valid": True})
        rows.append(row)

    def summarize_all(rs):
        out = eval_plans.summarize(rs)
        for split in args.splits:
            out[split] = eval_plans.summarize([r for r in rs if r["split"] == split])
        out["plain"] = eval_plans.summarize([r for r in rs if not r["note"]])
        out["notes"] = eval_plans.summarize([r for r in rs if r["note"]]) if any(r["note"] for r in rs) else None
        return out

    summary = summarize_all(rows)
    if K > 1:
        summary["best_of_k"] = {"k": K, **summarize_all(bok_rows)}
    summary.update({"model": args.model, "seed": args.seed, "thinking": args.thinking, "regen_s": round(regen_s),
                    "generation_s": round(gen_s), "simulation_s": round(sim_s), "simulations": len(jobs),
                    "sim_workers": args.sim_workers, "temperature": args.temperature, "top_p": args.top_p,
                    "setup": deps, "python": sys.version.split()[0]})
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
