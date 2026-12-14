"""Turn passed teacher episodes into Halo SFT rows (10 Dec 2026).

Input: runs/<run>/teacher/s*/traj.jsonl (proxy records: last request + final reply per task) joined with
results.jsonl (hidden-check verdicts) on the task tag. Keeps only episodes whose task PASSED every hidden check and
whose final reply ended normally. Output rows use the OpenAI message shape Halo's SFT loader reads
(conversation_field: prompt, tools_field: tools), with tool-call arguments as mappings (Gemma 4 template).
The teacher's private reasoning (reasoning_content) is dropped: the student learns the visible tool calls and
replies only.

    python build_sft.py --runs DIR [DIR ...] --out data/train.jsonl [--max_chars 400000] [--exclude_sessions a,b]
                        [--notes] [--note_chars 400] [--dedup]

--notes (11 Dec 2026, pilot "sft_notes"): every assistant turn that calls tools gets a short visible note before the
calls, so the student sees why each step is taken. Where the teacher's reasoning was saved (MiniMax, GLM) the note is
the start of that reasoning, cut at a sentence end within --note_chars; otherwise (DeepSeek: its intermediate reasoning
was not kept in the history) a generated progress note lists the calls made so far and the calls about to be made.
--dedup drops an assistant turn (and its tool results) that repeats the previous turn's tool calls exactly.
Defaults reproduce the original rows.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def norm_msg(m):
    m = dict(m)
    m.pop("reasoning_content", None)
    m.pop("reasoning", None)
    out = {"role": m["role"]}
    if m["role"] == "assistant":
        out["content"] = m.get("content") or ""
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                args = c["function"].get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        return None
                calls.append({"id": c.get("id"), "type": "function",
                              "function": {"name": c["function"]["name"], "arguments": args}})
            out["tool_calls"] = calls
    elif m["role"] == "tool":
        out["content"] = m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
        out["tool_call_id"] = m.get("tool_call_id")
        if m.get("name"):
            out["name"] = m["name"]
    else:
        c = m.get("content")
        if isinstance(c, list):  # LangChain sometimes sends content parts
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
        out["content"] = c or ""
    return out


def short_reasoning(text, limit):
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    return cut[: end + 1] if end > limit // 3 else cut.rstrip() + " ..."


def call_label(c):
    f = c["function"]
    args = f.get("arguments") or {}
    who = next((str(args[k]) for k in ("drone_id", "drone", "drone_name", "id") if isinstance(args, dict) and k in args), "")
    return f"{f['name']}({who})" if who else f["name"]


def progress_note(done, calls):
    from collections import Counter
    if done:
        cnt = Counter(done)
        so_far = ", ".join(f"{k} x{v}" if v > 1 else k for k, v in cnt.items())
        head = f"Progress: {len(done)} calls so far ({so_far})."
    else:
        head = "Progress: starting the mission."
    return f"{head} Next: {', '.join(call_label(c) for c in calls)}."


def add_notes(raw_msgs, msgs, limit):
    """raw_msgs: the teacher's messages before norm_msg (they may carry reasoning); msgs: normalised, same order."""
    done = []
    for raw, m in zip(raw_msgs, msgs):
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        r = raw.get("reasoning_content") or raw.get("reasoning") or ""
        note = short_reasoning(r, limit) if r.strip() else progress_note(done, m["tool_calls"])
        body = (m.get("content") or "").strip()
        m["content"] = note + ("\n\n" + body if body else "")
        done += [call_label(c) for c in m["tool_calls"]]
    return msgs


def dedup(msgs):
    out, prev, skip_ids, dropped = [], None, set(), 0
    for m in msgs:
        if m["role"] == "tool" and m.get("tool_call_id") in skip_ids:
            continue
        if m["role"] == "assistant" and m.get("tool_calls"):
            sig = json.dumps([(c["function"]["name"], c["function"].get("arguments")) for c in m["tool_calls"]],
                             sort_keys=True)
            if sig == prev:
                skip_ids |= {c.get("id") for c in m["tool_calls"]}
                dropped += 1
                continue
            prev = sig
        out.append(m)
    return out, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_chars", type=int, default=400000)
    ap.add_argument("--exclude_sessions", default="")
    ap.add_argument("--notes", action="store_true")
    ap.add_argument("--note_chars", type=int, default=400)
    ap.add_argument("--dedup", action="store_true")
    a = ap.parse_args()
    excl = set(x for x in a.exclude_sessions.split(",") if x)
    rows, seen, why = [], set(), Counter()
    for run in a.runs:
        for sd in sorted(x for x in Path(run).glob("teacher/*") if x.is_dir()):
            res = {}
            if (sd / "results.jsonl").exists():
                for line in open(sd / "results.jsonl"):
                    r = json.loads(line)
                    if r.get("tag"):
                        res[r["tag"]] = r
            if not (sd / "traj.jsonl").exists():
                continue
            for line in open(sd / "traj.jsonl"):
                t = json.loads(line)
                r = res.get(t["tag"])
                if r is None:
                    why["no_result"] += 1
                    continue
                if r["session"] in excl:
                    why["excluded_session"] += 1
                    continue
                if not r.get("passed"):
                    why["failed_checks"] += 1
                    continue
                if t.get("finish") not in ("stop", None) or not t.get("response"):
                    why[f"finish_{t.get('finish')}"] += 1
                    continue
                if (t["response"] or {}).get("tool_calls"):
                    why["ends_in_tool_call"] += 1
                    continue
                raw_msgs = list(t["messages"]) + [t["response"]]
                msgs = [norm_msg(m) for m in raw_msgs]
                if any(m is None for m in msgs):
                    why["bad_arguments"] += 1
                    continue
                if a.notes:
                    msgs = add_notes(raw_msgs, msgs, a.note_chars)
                if a.dedup:
                    msgs, nd = dedup(msgs)
                    why["dedup_turns_dropped"] += nd
                if msgs[0]["role"] != "system" or msgs[1]["role"] != "user":
                    why["odd_start"] += 1
                    continue
                n = len(json.dumps(msgs))
                if n > a.max_chars:
                    why["too_long"] += 1
                    continue
                key = hashlib.sha1(json.dumps(msgs[1:], sort_keys=True).encode()).hexdigest()
                if key in seen:
                    why["duplicate"] += 1
                    continue
                seen.add(key)
                tier = next((x for x in ("Easy", "Intermediate", "Moderate", "Hard", "Extreme")
                             if f"_{x}_" in r["session"]), "?")
                rows.append({"prompt": msgs, "tools": t["tools"],
                             "meta": {"tag": t["tag"], "teacher": t["model"], "difficulty": r.get("difficulty"),
                                      "template": r.get("template"), "session": r["session"], "tier": tier,
                                      "task_id": r["task_id"], "n_calls": t.get("n_calls"), "chars": n}})
                why["passed_candidates"] += 1
    # one episode per task: the shortest passing run (fewest model calls, then fewest characters)
    best = {}
    for row in rows:
        k = (row["meta"]["session"], row["meta"]["task_id"])
        if k not in best or (row["meta"]["n_calls"] or 0, row["meta"]["chars"]) < \
                (best[k]["meta"]["n_calls"] or 0, best[k]["meta"]["chars"]):
            best[k] = row
    why["same_task_longer_dropped"] = len(rows) - len(best)
    rows = list(best.values())
    why["kept"] = len(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(dict(why))
    print("by difficulty", Counter(r["meta"]["difficulty"] for r in rows))
    print("by teacher", Counter(r["meta"]["teacher"] for r in rows))


if __name__ == "__main__":
    main()
