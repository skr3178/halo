"""Headless MultiUAV-Plat task runner (pilot, 9 Dec 2026).

Does what the repo's GUI checker (controller/check_ui/agent_checker.py::check_single_task) does, without Tk:
for each task: reload the session from its file, set it current, land + charge all drones, send the task text to
the Agent4Drone service (async job, poll, cancel on timeout), then evaluate the task's hidden check tree with the
ADMIN key and record pass/fail, checks passed, token usage and wall time.

Difference from the GUI defaults: the session is reloaded from file before every task (GUI default: off), so every
task starts from the same state. Everything else follows the GUI defaults (land + charge on, main task text only).

    python runner.py --tasks tasks.json --out results.jsonl --server http://127.0.0.1:8000 \
        --agent http://127.0.0.1:18000 --timeout 300
"""
import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import requests

sys.path.insert(0, os.environ.get("MUAV_ROOT", "/opt/MultiUAV-Plat") + "/controller")
from utils import normalize_session_canvas_fields  # noqa: E402

ADMIN_KEY = "admin_key_for_the_controller_only_12"  # public, from controller/app_settings.py (DEFAULT_API_KEY)
H = {"X-API-Key": ADMIN_KEY, "Content-Type": "application/json"}


def api(server, method, path, data=None, params=None):
    r = requests.request(method, server + path, json=data, params=params, headers=H, timeout=60)
    r.raise_for_status()
    return r.json() if r.content else None


def eval_node(server, node, sid):
    if "checks" in node:
        logic = node.get("logic", "and").lower()
        res, det = [], []
        for c in node.get("checks") or []:
            ok, d = eval_node(server, c, sid)
            res.append(ok)
            det += d
        if logic == "and":
            return (all(res) if res else True), det
        if logic == "or":
            return (any(res) if res else False), det
        if logic == "not":
            return (not all(res) if res else True), det
        return False, det
    endpoint = node.get("endpoint") or node.get("path", "")
    params = dict(node.get("parameters", {}))
    expect = node.get("expect", True)
    if isinstance(expect, dict) and "result" in expect:
        expect = bool(expect["result"])
    elif not isinstance(expect, bool):
        expect = True
    params.setdefault("session_id", sid)
    try:
        resp = api(server, "GET", endpoint, params=params)
        actual = resp.get("result", False) if isinstance(resp, dict) else False
    except Exception as e:  # noqa: BLE001
        return False, [{"endpoint": endpoint, "ok": False, "error": str(e)[:200]}]
    return actual == expect, [{"endpoint": endpoint, "ok": actual == expect}]


class AgentProc:
    """Owns the Agent4Drone service process so a timed-out job can be stopped for real.

    The service's cancel endpoint only flags the job; its LangChain loop kept calling the model after cancellation
    (pilot: Gemma 26B, 40.4M prompt tokens at vLLM vs 6.9M counted by the agent). On a timeout we kill the whole
    process group and start a fresh service before the checks run, so no stray commands move the drones.
    """

    def __init__(self, cmd, cwd, log, url):
        self.cmd, self.cwd, self.log, self.url, self.p = cmd, cwd, log, url, None

    def start(self):
        self.p = subprocess.Popen(shlex.split(self.cmd), cwd=self.cwd, stdout=open(self.log, "a"),
                                  stderr=subprocess.STDOUT, start_new_session=True)
        t = time.time()
        while time.time() - t < 300:
            if self.p.poll() is not None:
                raise RuntimeError(f"agent service exited {self.p.returncode}")
            try:
                if requests.get(f"{self.url}/health", timeout=5).ok:
                    return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2)
        raise RuntimeError("agent service not healthy after 300 s")

    def restart(self):
        if self.p and self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGKILL)
            self.p.wait()
        self.start()


def run_task(server, agent, sess_file, task_id, timeout, agent_proc=None, tag_url=None):
    payload = json.load(open(sess_file))
    sid = payload["id"]
    req = normalize_session_canvas_fields(dict(payload, status="inactive"))
    api(server, "POST", f"/sessions/{sid}", req)
    api(server, "POST", f"/sessions/{sid}/set-current")
    api(server, "POST", "/drones/land_all")
    time.sleep(2)
    api(server, "POST", "/drones/charge_all")
    time.sleep(2)
    task = api(server, "GET", f"/sessions/{sid}/tasks/{task_id}")
    command = task.get("content", "")
    tag = f"{Path(sess_file).name}|{task_id}|{uuid.uuid4().hex[:8]}"
    if tag_url:  # tells the logging proxy which task the next model calls belong to
        requests.post(tag_url, json={"tag": tag}, timeout=30)
    t0 = time.time()
    job = requests.post(f"{agent}/agent/command/async", json={"command": command}, timeout=30).json()
    jid, status, info = job["job_id"], "queued", {}
    while time.time() - t0 < timeout:
        time.sleep(3)
        try:
            info = requests.get(f"{agent}/agent/jobs/{jid}", timeout=30).json()
        except Exception:  # noqa: BLE001
            continue
        status = str(info.get("status", "")).lower()
        if status in ("completed", "failed", "cancelled"):
            break
    else:
        status = "timeout"
        if agent_proc:  # hard stop: kill and restart the service (its result for this job is lost; counted as timeout)
            agent_proc.restart()
            info = {}
        else:
            requests.post(f"{agent}/agent/jobs/{jid}/cancel", timeout=30)
            time.sleep(5)
            try:
                info = requests.get(f"{agent}/agent/jobs/{jid}", timeout=30).json()
            except Exception:  # noqa: BLE001
                pass
    secs = time.time() - t0
    passed, det = eval_node(server, task.get("execution_check_apis") or {"checks": []}, sid)
    result = info.get("result") or {}
    usage = result.get("token_usage") or {}
    return {
        "session": Path(sess_file).name, "task_id": task_id, "tag": tag, "difficulty": task.get("difficulty"),
        "template": task.get("originated_from"),
        "command": command, "agent_status": status, "agent_error": (info.get("error") or "")[:500],
        "passed": bool(passed and det), "checks_passed": sum(d["ok"] for d in det), "checks_total": len(det),
        "seconds": round(secs, 1), "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"), "llm_calls": usage.get("llm_calls"),
        "steps": len(result.get("intermediate_steps") or []), "output": (result.get("output") or "")[:500],
        "check_detail": det,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--sessions_dir", default="/opt/bench")
    ap.add_argument("--out", required=True)
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--agent", default="http://127.0.0.1:18000")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--agent_cmd", default=None, help="if set, the runner starts and owns the agent service")
    ap.add_argument("--agent_cwd", default="/opt/MultiUAV-Plat/agent4drone")
    ap.add_argument("--agent_log", default="agent.log")
    ap.add_argument("--tag_url", default=None, help="logging proxy tag endpoint (records the teacher's calls per task)")
    a = ap.parse_args()
    tasks = json.load(open(a.tasks))
    agent_proc = None
    if a.agent_cmd:
        agent_proc = AgentProc(a.agent_cmd, a.agent_cwd, a.agent_log, a.agent)
        agent_proc.start()
    with open(a.out, "a") as f:
        for i, t in enumerate(tasks):
            try:
                row = run_task(a.server, a.agent, f"{t.get('sessions_dir', a.sessions_dir)}/{t['session']}", t["task_id"], a.timeout,
                               agent_proc, a.tag_url)
            except Exception as e:  # noqa: BLE001
                row = {"session": t["session"], "task_id": t["task_id"], "passed": False, "harness_error": str(e)[:500]}
                if agent_proc:
                    try:
                        agent_proc.restart()
                    except Exception:  # noqa: BLE001
                        pass
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(tasks)}] {row['session'][:30]} {row['task_id']} passed={row['passed']} "
                  f"checks={row.get('checks_passed')}/{row.get('checks_total')} {row.get('agent_status')} "
                  f"{row.get('seconds')}s tok={row.get('prompt_tokens')}/{row.get('completion_tokens')}", flush=True)
    if a.tag_url:
        requests.post(a.tag_url, json={"tag": None}, timeout=30)  # flush the last task's record
    if agent_proc and agent_proc.p and agent_proc.p.poll() is None:  # free the port for the next ladder pass
        os.killpg(agent_proc.p.pid, signal.SIGKILL)
        agent_proc.p.wait()


if __name__ == "__main__":
    main()
