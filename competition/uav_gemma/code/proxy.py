"""Logging proxy between Agent4Drone and a hosted teacher model (10 Dec 2026).

Each simulator+agent stack talks to http://127.0.0.1:<port>/<stack>/v1 as if it were an OpenAI-compatible server.
The proxy swaps in that stack's teacher model, forwards to the upstream API (Nebius Token Factory), retries on
429/5xx, and records:
  - calls.jsonl: one line per model call (tag, latency, usage incl. cached tokens, finish reason)
  - traj.jsonl:  one line per task: the LAST call's request (system prompt, full message history, tool schemas)
                 plus the teacher's final reply. Agent4Drone resends the whole history each call, so the last call
                 holds the complete episode.
The runner sets the current task with POST /<stack>/tag {"tag": ...}; a call is kept only if the stack's tag is
unchanged when its reply arrives (so a killed job's late call cannot leak into the next task).

    python proxy.py --port 9000 --map s0=deepseek-ai/DeepSeek-V4.1-Flash-1017,s1=zai-org/GLM-5.3-Flash --out /work/out
"""
import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=9000)
ap.add_argument("--map", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--upstream", default="https://api.tokenfactory.nebius.com/v1")
ap.add_argument("--max_tokens", type=int, default=0, help="cap per reply (0 = leave to the agent)")
ap.add_argument("--seed", type=int, default=None, help="sampling seed sent with every request (eval)")
ap.add_argument("--max_prompt_tokens", type=int, default=0,
                help="episode budget: once a task's prompt passed this, refuse further calls (0 = off). Batch 1: "
                     "75%% of the cost was in calls over 32K tokens, episodes too long to train on")
A = ap.parse_args()
MAP = dict(kv.split("=", 1) for kv in A.map.split(","))
KEY = os.environ.get("UPSTREAM_API_KEY") or os.environ.get("NEBIUS_API_KEY") or "EMPTY"
OUT = Path(A.out)
TAG, LAST, NCALLS, MAXP = {}, {}, {}, {}
app = FastAPI()
client = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=30), limits=httpx.Limits(max_connections=200))


def _append(stack, fname, obj):
    d = OUT / stack
    d.mkdir(parents=True, exist_ok=True)
    with open(d / fname, "a") as f:
        f.write(json.dumps(obj) + "\n")


def _flush(stack):
    rec = LAST.pop(stack, None)
    if rec:
        rec["n_calls"] = NCALLS.get((stack, rec["tag"]), 0)
        _append(stack, "traj.jsonl", rec)


@app.post("/{stack}/tag")
async def set_tag(stack: str, req: Request):
    body = await req.json()
    _flush(stack)
    TAG[stack] = body.get("tag")
    return {"ok": True}


@app.get("/health")
async def health():
    return {"ok": True, "map": MAP}


@app.post("/{stack}/v1/chat/completions")
async def chat(stack: str, req: Request):
    body = await req.json()
    tag = TAG.get(stack)
    model = MAP[stack]
    want_stream = bool(body.pop("stream", False))
    body.pop("stream_options", None)
    body["model"] = model
    if A.max_prompt_tokens and MAXP.get((stack, tag), 0) > A.max_prompt_tokens:
        _append(stack, "calls.jsonl", {"tag": tag, "t": round(time.time(), 2), "model": model, "status": 400,
                                       "err": "episode token budget exceeded", "usage": None})
        return JSONResponse({"error": {"message": "episode token budget exceeded (data-generation cap)"}},
                            status_code=400)
    if A.seed is not None:
        body["seed"] = A.seed
    if A.max_tokens and not body.get("max_tokens"):
        body["max_tokens"] = A.max_tokens
    t0 = time.time()
    r, err = None, None
    for attempt in range(10):
        try:
            r = await client.post(f"{A.upstream}/chat/completions", json=body,
                                  headers={"Authorization": f"Bearer {KEY}"})
            if r.status_code in (408, 409, 425, 429, 500, 502, 503, 504):
                err = f"{r.status_code}: {r.text[:300]}"
                await asyncio.sleep(min(60, 2 ** attempt))
                continue
            break
        except httpx.HTTPError as e:
            err = repr(e)[:300]
            await asyncio.sleep(min(60, 2 ** attempt))
    ok = r is not None and r.status_code == 200
    data = r.json() if ok else {"error": {"message": err or (r.text[:500] if r is not None else "no response")}}
    NCALLS[(stack, tag)] = NCALLS.get((stack, tag), 0) + 1
    if ok:
        MAXP[(stack, tag)] = max(MAXP.get((stack, tag), 0), (data.get("usage") or {}).get("prompt_tokens") or 0)
    ch = (data.get("choices") or [{}])[0] if ok else {}
    _append(stack, "calls.jsonl", {
        "tag": tag, "t": round(t0, 2), "latency": round(time.time() - t0, 2), "status": r.status_code if r else None,
        "model": model, "usage": data.get("usage"), "finish": ch.get("finish_reason"), "n_msgs": len(body["messages"]),
        "stream_requested": want_stream, "err": None if ok else err})
    if ok and TAG.get(stack) == tag and tag is not None:
        LAST[stack] = {"tag": tag, "model": model, "messages": body["messages"], "tools": body.get("tools"),
                       "params": {k: v for k, v in body.items() if k not in ("messages", "tools")},
                       "response": ch.get("message"), "finish": ch.get("finish_reason"), "usage": data.get("usage")}
    if not ok:
        return JSONResponse(data, status_code=(r.status_code if r is not None else 502))
    if want_stream:  # replay the full reply as a single SSE chunk (Agent4Drone does not stream; kept for safety)
        msg = ch.get("message") or {}
        delta = {"role": "assistant", "content": msg.get("content")}
        if msg.get("tool_calls"):
            delta["tool_calls"] = [dict(c, index=i) for i, c in enumerate(msg["tool_calls"])]
        chunk = {"id": data.get("id"), "object": "chat.completion.chunk", "created": data.get("created"),
                 "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": ch.get("finish_reason")}],
                 "usage": data.get("usage")}

        async def gen():
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return JSONResponse(data)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=A.port, log_level="warning")
