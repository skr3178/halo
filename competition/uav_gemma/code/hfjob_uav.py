"""HF Jobs driver for MultiUAV-Plat teacher runs (10 Dec 2026, user's go; Halo credits only).

CPU-only job: N parallel stacks, each = simulator server (own copy, own port) + Agent4Drone service (own copy, own
port) + runner. All agents call one logging proxy (proxy.py), which forwards to Nebius Token Factory with each
stack's teacher model and records every episode. Optionally generates fresh sessions first (gen_sessions.py).

Config comes from JOB_CFG (JSON in the env), e.g.
  {"run": "teacher_pilot", "gen": {"per_config": 1, "start": 11, "seed": 1},
   "stacks": [{"teacher": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "tasks": "tasks_pilot.json", "sessions": "bench"}],
   "timeout": 300}
"tasks" is a file in the work repo's code/ folder, or "gen:<i>/<n>" = shard i of n of the generated tasks.
"sessions" is "bench" (official benchmark from the repo's zip) or "gen" (this job's generated sessions) or
"repo:<path>" (session files under <path> in the work repo).
Outputs go to the private dataset repo sangramrout/uav-gemma-data under runs/<run>/ (every 10 min and at the end).
"""
import json
import os
import shutil
import subprocess
import threading
import time
import traceback
import urllib.request
from pathlib import Path

REPO = "sangramrout/uav-gemma-data"
COMMIT_FULL = "1794e45e421fb5de03094f0b63f9ca95f86ab42f"
W = Path(os.environ.get("UAV_WORK", "/work"))  # eval_command.py runs this file locally with its own paths
SRC = Path(os.environ.get("UAV_SRC", str(W / "src" / "code")))
OUT = Path(os.environ.get("UAV_OUT", str(W / "out")))
OPT = os.environ.get("UAV_OPT", "/opt")
ROOT = Path(f"{OPT}/MultiUAV-Plat")
UPLOAD = os.environ.get("UAV_UPLOAD", "1") == "1"
CFG = json.loads(os.environ["JOB_CFG"])
RUN = CFG["run"]
T0 = time.time()
ENV = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYTHONUNBUFFERED="1",
           MUAV_ROOT=str(ROOT))


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)
    with open(OUT / "driver.log", "a") as f:
        f.write(" ".join(str(x) for x in a) + "\n")


def sh(cmd, **kw):
    log("$", cmd[:300])
    subprocess.run(cmd, shell=True, check=True, env=ENV, **kw)


def wait(url, proc, logf, limit=300):
    t = time.time()
    while time.time() - t < limit:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{url}: process exited {proc.returncode}: {Path(logf).read_text()[-3000:]}")
        try:
            urllib.request.urlopen(url, timeout=5)
            return
        except Exception:  # noqa: BLE001
            time.sleep(2)
    raise RuntimeError(f"{url} not ready after {limit}s: {Path(logf).read_text()[-3000:]}")


def upload(final=False):
    if not UPLOAD:
        return
    from huggingface_hub import HfApi
    try:
        HfApi().upload_folder(folder_path=str(OUT), path_in_repo=f"runs/{RUN}", repo_id=REPO, repo_type="dataset",
                              commit_message=f"{RUN} {'final' if final else 'partial'} {(time.time() - T0) / 60:.0f} min")
    except Exception as e:  # noqa: BLE001
        log("upload failed", repr(e)[:300])


def uploader(stop):
    while not stop.wait(600):
        upload()


def setup():
    if Path(f"{OPT}/agent/bin/python").exists() and Path(f"{OPT}/srv/bin/python").exists() and (ROOT / "server").exists():
        log("setup: reusing", OPT)  # a later seed of eval_command.py in the same container
        return
    sh("command -v uv || python3 -m pip install -q --break-system-packages uv")
    # pinned commit as a tarball (no git needed; works in the vLLM image too)
    sh(f"mkdir -p {ROOT} && python3 -c \"import urllib.request; urllib.request.urlretrieve("
       f"'https://codeload.github.com/zhangsheng93/MultiUAV-Plat/tar.gz/{COMMIT_FULL}', '{OPT}/muav.tgz')\" && "
       f"tar -xzf {OPT}/muav.tgz -C {ROOT} --strip-components=1")
    sh(f"cd {ROOT}/benchmark && mkdir -p {OPT}/bench && python3 -m zipfile -e benchmark.zip {OPT}/bench_raw && "
       f"find {OPT}/bench_raw -name '*.json' -exec cp {{}} {OPT}/bench/ \\;")
    # simulator: repo pins fastapi 0.104.1 (starlette 0.27), whose request-logging middleware hangs POST bodies;
    # unpinned fastapi/starlette/pydantic as in the pilot.
    sh(f"uv venv -q --python 3.11 {OPT}/srv && uv pip install -q --python {OPT}/srv/bin/python fastapi httpx uvicorn "
       "pygame==2.5.2 pydantic typing-extensions python-dotenv==1.0.0 geopy==2.4.0 Pillow==10.4.0 shapely numpy")
    sh(f"uv venv -q --python 3.12 {OPT}/agent && uv pip install -q --python {OPT}/agent/bin/python 'langchain>=1.0' "
       "langchain-openai langchain-ollama langchain-core shapely matplotlib numpy fastapi uvicorn pydantic requests "
       "httpx")
    sh(f"{OPT}/agent/bin/python -c 'import langchain, langchain_openai; print(langchain.__version__)'")
    sh(f"uv pip freeze --python {OPT}/agent/bin/python > {OUT}/logs/agent_freeze.txt; "
       f"uv pip freeze --python {OPT}/srv/bin/python > {OUT}/logs/srv_freeze.txt")


def start_vllm(v):
    """Serve the student with vLLM (Halo's image): base model as "base", optional LoRA adapters by name."""
    args = ["vllm", "serve", v["model"], "--served-model-name", "base", "--port", "8100", "--max-model-len",
            str(v.get("max_len", 65536)), "--enable-auto-tool-choice", "--gpu-memory-utilization", "0.90",
            "--max-num-seqs", str(v.get("max_num_seqs", 32)), *v.get("args", [])]
    adapters = v.get("adapters") or {}
    if adapters:
        from huggingface_hub import snapshot_download
        mods = []
        for name, spec in adapters.items():  # "repo_id", "repo_id:subfolder" or a local folder
            if Path(spec).is_dir():
                mods.append(f"{name}={spec}")
                continue
            rid, sub = (spec.split(":", 1) + [""])[:2]
            d = snapshot_download(rid, allow_patterns=[f"{sub}/*"] if sub else ["adapter_*", "*.json"],
                                  local_dir=f"{W}/adapters/{name}")
            mods.append(f"{name}={d}/{sub}" if sub else f"{name}={d}")
        args += ["--enable-lora", "--max-lora-rank", str(v.get("max_lora_rank", 64)), "--lora-modules", *mods]
    lf = OUT / "logs" / "vllm.log"
    p = subprocess.Popen(args, stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=ENV)
    wait("http://127.0.0.1:8100/v1/models", p, lf, limit=1800)
    log("vLLM up", urllib.request.urlopen("http://127.0.0.1:8100/v1/models", timeout=10).read().decode()[:500])
    return p


def vllm_metrics():
    try:
        txt = urllib.request.urlopen("http://127.0.0.1:8100/metrics", timeout=10).read().decode()
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for line in txt.splitlines():
        for k in ("vllm:prompt_tokens_total", "vllm:generation_tokens_total", "vllm:request_success_total",
                  "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"):
            if line.startswith(k):
                out[k] = out.get(k, 0.0) + float(line.rsplit(" ", 1)[-1])
    return out


def start_server(i):
    d = Path(f"{OPT}/stack{i}")
    if not (d / "server").exists():
        shutil.copytree(ROOT / "server", d / "server")
    lf = OUT / "logs" / f"server{i}.log"
    p = subprocess.Popen([f"{OPT}/srv/bin/python", "main.py", "--api-only", "--host", "127.0.0.1", "--port",
                          str(8000 + i)], cwd=d / "server", stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=ENV)
    wait(f"http://127.0.0.1:{8000 + i}/docs", p, lf)
    return p


def prep_agent(i, route=None):
    route = route or f"s{i}"
    d = Path(f"{OPT}/stack{i}/agent4drone")
    if not d.exists():
        shutil.copytree(ROOT / "agent4drone", d)
    settings = {
        "selected_provider": "teacher", "uav_base_url": f"http://127.0.0.1:{8000 + i}", "uav_api_key": "",
        "share_blackboard_by_session": True, "toolchain_json_recording": False,
        "provider_configs": {"teacher": {"type": "openai-compatible", "base_url": f"http://127.0.0.1:9000/{route}/v1",
                                         "requires_api_key": False, "api_key": "EMPTY", "default_model": "teacher"}},
    }
    (d / "llm_settings.json").write_text(json.dumps(settings))
    cmd = (f"{OPT}/agent/bin/python -c \"import uvicorn, agent_api_service as m; "
           f"uvicorn.run(m.app, host='127.0.0.1', port={18000 + i}, log_level='warning')\"")
    return d, cmd


def tasks_from(spec, gen_dir):
    if spec == "pool" or spec.startswith("pool:"):  # quota-selected tasks (same selection for every stack);
        pool = select_pool(gen_dir, CFG.get("pool", {}))  # "pool:i/n" = shard i of n
        if ":" in spec:
            i, n = map(int, spec[5:].split("/"))
            pool = pool[i::n]
        return pool
    if spec.startswith("gen:"):
        i, n = map(int, spec[4:].split("/"))
        allt = []
        for f in sorted(gen_dir.glob("*.json")):
            if f.name.startswith("_"):
                continue
            s = json.load(open(f))
            allt += [{"session": f.name, "task_id": t["id"], "difficulty": t.get("difficulty")} for t in s["tasks"]]
        return allt[i::n]
    if "@" in spec:  # "<tasks file>@i/n" = shard i of n of a task list (eval_command.py)
        f, sh_ = spec.rsplit("@", 1)
        i, n = map(int, sh_.split("/"))
        return json.load(open(SRC / f))[i::n]
    return json.load(open(SRC / spec))


TIERS = ("Easy", "Intermediate", "Moderate", "Hard", "Extreme")


def tier_of(name):
    return next((t for t in TIERS if f"_{t}_" in name), "?")


def text_key(task):
    """Normalised task wording (what the agent reads), for the train/eval overlap filter."""
    import hashlib
    import re
    return hashlib.sha1(re.sub(r"\s+", " ", str(task.get("content") or "")).strip().lower().encode()).hexdigest()


def select_pool(sess_dir, pc):
    """Quota-based task pool: per tier, up to per_tier[difficulty] tasks; per template, at most
    max_per_template[difficulty] across the whole pool (easy tasks capped low: base Gemma already passes them)."""
    import random
    rng = random.Random(pc.get("seed", 0))
    skip = set(json.load(open(SRC / pc["exclude_text_hashes"]))) if pc.get("exclude_text_hashes") else set()
    allt = []
    for f in sorted(Path(sess_dir).glob("*.json")):
        if f.name.startswith("_"):
            continue
        for t in json.load(open(f))["tasks"]:
            if skip and text_key(t) in skip:  # same wording as a training-session task: never evaluated
                continue
            allt.append({"session": f.name, "task_id": t["id"], "difficulty": t.get("difficulty"),
                         "template": (t.get("originated_from") or "").replace("Task Template ", "")
                         .replace(" created by Built-in template", ""), "tier": tier_of(f.name)})
    rng.shuffle(allt)
    per_tier, cap = pc.get("per_tier", {}), pc.get("max_per_template", {})
    n_tier, n_tmpl, pool = {}, {}, []
    for t in allt:
        d = t["difficulty"]
        kt, km = (t["tier"], d), (t["template"], d)
        lim = round(per_tier.get(d, 0) * pc.get("tier_scale", {}).get(t["tier"], 1.0))
        if n_tier.get(kt, 0) >= lim or n_tmpl.get(km, 0) >= cap.get(d, 10 ** 9):
            continue
        n_tier[kt] = n_tier.get(kt, 0) + 1
        n_tmpl[km] = n_tmpl.get(km, 0) + 1
        pool.append(t)
    return pool


def proc_top():
    """Which processes eat the CPU (batch 1 saw load 190 on 8 vCPU): top 4 by CPU with thread counts, and totals."""
    try:
        out = subprocess.run(["ps", "-eo", "pcpu,nlwp,args", "--sort=-pcpu", "--no-headers"], capture_output=True,
                             text=True, timeout=20).stdout.splitlines()
        nproc, nthr = len(out), sum(int(x.split()[1]) for x in out if len(x.split()) > 1)
        top = "; ".join(f"{x.split(None, 2)[0]}%/{x.split(None, 2)[1]}t {x.split(None, 2)[2][:60]}" for x in out[:4])
        return f"procs {nproc} threads {nthr} top: {top}"
    except Exception as e:  # noqa: BLE001
        return f"ps failed {e!r}"[:100]


def run_ladder(servers, sess):
    """Cheapest-first ladder: pass k runs its teacher on the tasks no earlier pass solved (optionally only some
    difficulties/tiers, at most max_tasks). Each pass = n_stacks parallel runners on the same simulators."""
    lad = CFG["ladder"]
    pool = select_pool(sess, CFG.get("pool", {}))
    if CFG.get("extra_tasks"):  # e.g. probes on official sessions: [{"session","task_id","difficulty","sessions_dir"}]
        pool += CFG["extra_tasks"]
    (OUT / "pool.json").write_text(json.dumps(pool, indent=0))
    log("pool", len(pool), "tasks;", json.dumps({t: sum(1 for x in pool if x.get("tier") == t) for t in TIERS}))
    solved = set()
    for k, ps in enumerate(lad):
        todo = [t for t in pool if (t["session"], t["task_id"]) not in solved]
        if ps.get("on", "all") == "all":
            todo = list(pool)
        if ps.get("only_difficulty"):
            todo = [t for t in todo if t.get("difficulty") in ps["only_difficulty"]]
        if ps.get("only_tiers"):
            todo = [t for t in todo if t.get("tier") in ps["only_tiers"] or t.get("sessions_dir")]
        todo = todo[: ps.get("max_tasks", 10 ** 9)]
        if not todo:
            log(f"pass {k}: nothing to do")
            continue
        n = min(ps.get("n_stacks", 4), len(todo))
        runners = []
        for i in range(n):
            if i not in servers:
                servers[i] = start_server(i)
            route = f"p{k}s{i}"
            adir, acmd = prep_agent(i, route)
            rd = OUT / "teacher" / route
            rd.mkdir(parents=True, exist_ok=True)
            tf = OUT / f"tasks_{route}.json"
            tf.write_text(json.dumps(todo[i::n]))  # tasks may carry their own sessions_dir (official-session probes)
            cmd = [f"{OPT}/agent/bin/python", str(SRC / "runner.py"), "--tasks", str(tf), "--sessions_dir", sess,
                   "--out", str(rd / "results.jsonl"), "--server", f"http://127.0.0.1:{8000 + i}",
                   "--agent", f"http://127.0.0.1:{18000 + i}", "--timeout", str(CFG.get("timeout", 300)),
                   "--agent_cmd", acmd, "--agent_cwd", str(adir),
                   "--agent_log", str(OUT / "logs" / f"agent_{route}.log"),
                   "--tag_url", f"http://127.0.0.1:9000/{route}/tag"]
            runners.append(subprocess.Popen(cmd, stdout=open(rd / "runner.log", "w"), stderr=subprocess.STDOUT,
                                            env=ENV))
        log(f"pass {k}: {ps['teacher']} on {len(todo)} tasks, {n} stacks")
        while any(r.poll() is None for r in runners):
            time.sleep(60)
            done = sum(sum(1 for _ in open(f)) for f in (OUT / "teacher").glob(f"p{k}s*/results.jsonl"))
            log(f"pass {k} progress {done}/{len(todo)} load {os.getloadavg()[0]:.1f} | {proc_top()}")
        res = [json.loads(x) for f in (OUT / "teacher").glob(f"p{k}s*/results.jsonl") for x in open(f)]
        newly = {(r["session"], r["task_id"]) for r in res if r.get("passed")} - solved
        solved |= newly
        log(f"pass {k} done: {len(newly)} newly solved; total solved {len(solved)}/{len(pool)}")
        upload()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "cfg.json").write_text(json.dumps(CFG, indent=1))
    stop = threading.Event()
    if UPLOAD:
        threading.Thread(target=uploader, args=(stop,), daemon=True).start()
    procs = []
    try:
        setup()
        stacks = CFG.get("stacks", [])
        gen_dir = OUT / "sessions"
        servers = {}
        if CFG.get("gen"):
            g = CFG["gen"]
            servers[0] = start_server(0)
            sh(f"{OPT}/agent/bin/python {SRC}/gen_sessions.py --server http://127.0.0.1:8000 --per_config "
               f"{g.get('per_config', 1)} --start {g.get('start', 11)} --seed {g.get('seed', 1)} --tasks "
               f"{g.get('tasks', 20)} --tiers {g.get('tiers', 'Easy,Intermediate,Moderate,Hard,Extreme')} "
               f"--out {gen_dir} > {OUT}/logs/gen.log 2>&1")
            log("generated", len(list(gen_dir.glob('*.json'))) - 1, "sessions")
            upload()
        if CFG.get("ladder"):
            mp = ",".join(f"p{k}s{i}={ps['teacher']}" for k, ps in enumerate(CFG["ladder"])
                          for i in range(ps.get("n_stacks", 4)))
        elif not stacks:
            return
        else:
            mp = ",".join(f"s{i}={s['teacher']}" for i, s in enumerate(stacks))
        pl = OUT / "logs" / "proxy.log"
        upstream = []
        if CFG.get("vllm"):
            procs.append(start_vllm(CFG["vllm"]))
            upstream = ["--upstream", "http://127.0.0.1:8100/v1"]
        proxy = subprocess.Popen([f"{OPT}/agent/bin/python", str(SRC / "proxy.py"), "--port", "9000", "--map", mp,
                                  "--out", str(OUT / "teacher"), "--max_tokens", str(CFG.get("max_tokens", 0)),
                                  "--max_prompt_tokens", str(CFG.get("max_prompt_tokens", 0)),
                                  *(["--seed", str(CFG["seed"])] if CFG.get("seed") is not None else []),
                                  *upstream],
                                 stdout=open(pl, "w"), stderr=subprocess.STDOUT, env=ENV)
        procs.append(proxy)
        wait("http://127.0.0.1:9000/health", proxy, pl)
        if CFG.get("ladder"):
            sess = {"gen": str(gen_dir)}.get(CFG.get("sessions", "gen"))
            if CFG.get("sessions", "").startswith("repo:"):
                sess = str(W / "src" / CFG["sessions"][5:])
            run_ladder(servers, sess)
            procs += list(servers.values())
            return
        runners = []
        for i, s in enumerate(stacks):
            if i not in servers:
                servers[i] = start_server(i)
            adir, acmd = prep_agent(i)
            sess = {"bench": f"{OPT}/bench", "gen": str(gen_dir)}.get(s.get("sessions", "bench"))
            if s.get("sessions", "").startswith("repo:"):
                sess = str(W / "src" / s["sessions"][5:])
            tasks = tasks_from(s["tasks"], Path(sess))
            tf = OUT / f"tasks_s{i}.json"
            tf.write_text(json.dumps(tasks))
            rd = OUT / "teacher" / f"s{i}"
            rd.mkdir(parents=True, exist_ok=True)
            cmd = [f"{OPT}/agent/bin/python", str(SRC / "runner.py"), "--tasks", str(tf), "--sessions_dir", sess,
                   "--out", str(rd / "results.jsonl"), "--server", f"http://127.0.0.1:{8000 + i}",
                   "--agent", f"http://127.0.0.1:{18000 + i}", "--timeout", str(CFG.get("timeout", 300)),
                   "--agent_cmd", acmd, "--agent_cwd", str(adir), "--agent_log", str(OUT / "logs" / f"agent{i}.log"),
                   "--tag_url", f"http://127.0.0.1:9000/s{i}/tag"]
            runners.append(subprocess.Popen(cmd, stdout=open(rd / "runner.log", "w"), stderr=subprocess.STDOUT,
                                            env=ENV))
            log(f"stack s{i}: {s['teacher']} on {len(tasks)} tasks ({s['tasks']}, sessions {s.get('sessions')})")
        procs += list(servers.values())
        while any(r.poll() is None for r in runners):
            time.sleep(60)
            done = [sum(1 for _ in open(OUT / "teacher" / f"s{i}" / "results.jsonl"))
                    if (OUT / "teacher" / f"s{i}" / "results.jsonl").exists() else 0 for i in range(len(stacks))]
            log("progress", done)
        log("runners finished", [r.returncode for r in runners])
        if CFG.get("vllm"):
            (OUT / "vllm_metrics.json").write_text(json.dumps(vllm_metrics(), indent=1))
        if CFG.get("general"):  # general-skills check (GSM8K + IFEval) on every served model, same vLLM server
            g = CFG["general"]
            sh(f"{OPT}/agent/bin/python {SRC}/general_check.py --base-url http://127.0.0.1:8100/v1 --models "
               f"{' '.join(g['models'])} --gsm-n {g.get('gsm_n', 300)} --data {g.get('data', SRC / 'general_data')} "
               f"--seed {CFG.get('seed') or 0} --out {OUT}/general > {OUT}/logs/general.log 2>&1")
    except Exception:  # noqa: BLE001
        log("ERROR", traceback.format_exc()[-3000:])
    finally:
        for p in procs:
            try:
                p.terminate()
            except Exception:  # noqa: BLE001
                pass
        stop.set()
        summarize()
        upload(final=True)
        log("DONE")


def summarize():
    rows = []
    for d in sorted(x for x in (OUT / "teacher").glob("*") if x.is_dir()) if (OUT / "teacher").exists() else []:
        rf = d / "results.jsonl"
        res = [json.loads(x) for x in open(rf)] if rf.exists() else []
        calls = [json.loads(x) for x in open(d / "calls.jsonl")] if (d / "calls.jsonl").exists() else []
        u = [c.get("usage") or {} for c in calls]
        cached = sum(((x.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for x in u)
        rows.append({"stack": d.name, "model": calls[0]["model"] if calls else None, "tasks": len(res),
                     "passed": sum(r.get("passed", False) for r in res),
                     "by_difficulty": {k: [sum(r.get("passed", False) for r in res if r.get("difficulty") == k),
                                           sum(1 for r in res if r.get("difficulty") == k)]
                                       for k in ("easy", "medium", "hard")},
                     "timeouts": sum(r.get("agent_status") == "timeout" for r in res),
                     "harness_errors": sum("harness_error" in r for r in res),
                     "calls": len(calls), "call_errors": sum(c.get("err") is not None for c in calls),
                     "prompt_tokens": sum(x.get("prompt_tokens") or 0 for x in u), "cached_tokens": cached,
                     "completion_tokens": sum(x.get("completion_tokens") or 0 for x in u),
                     "agent_seconds": round(sum(r.get("seconds") or 0 for r in res))})
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        log(json.dumps(r))


if __name__ == "__main__":
    main()
