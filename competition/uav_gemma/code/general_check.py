"""General-skills check: does fine-tuning hurt what the base model could already do?

    python3 general_check.py --base-url http://127.0.0.1:8100/v1 --models base uav --data general_data --out <dir>

(Adapted from our ft-nemotron entry's check, 10 Dec 2026.) Two public sets, the same prompts and sampling for every
model, greedy with thinking off by default (the drone agent's mode); --modes think,nothink adds thinking on:
- GSM8K test (math): the first `--gsm-n` questions of a seeded shuffle; correct = the last number of the reply
  equals the reference answer.
- IFEval (instruction following): strict prompt-level accuracy (every instruction of the prompt followed) and
  instruction-level accuracy. The checks are our own re-implementation of the 25 published instruction types
  from their descriptions, without nltk/langdetect: sentences and words are counted with regular expressions,
  and the 31 prompts that need language detection are left out. So the numbers are comparable between models
  here, not with published IFEval scores.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GSM_SUFFIX = "\n\nSolve the problem. Finish with the final answer on its own line in the form: #### <number>"


def chat(base_url: str, model: str, prompt: str, thinking: bool, seed: int) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "seed": seed,
            "max_tokens": 4096 if thinking else 2048, "chat_template_kwargs": {"enable_thinking": thinking},
            **({"temperature": 0.6, "top_p": 0.95} if thinking else {"temperature": 0.0})}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    err = ""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                out = json.loads(resp.read())
            return {"content": out["choices"][0]["message"].get("content") or "",
                    "finish": out["choices"][0].get("finish_reason"),
                    "tokens": out.get("usage", {}).get("completion_tokens")}
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    return {"content": "", "error": err}


# ---------------------------------------------------------------- GSM8K

def gsm_gold(answer: str) -> float:
    return float(answer.split("####")[-1].strip().replace(",", ""))


def gsm_pred(text: str) -> float | None:
    tail = text.split("####")[-1] if "####" in text else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", tail)
    if not nums:
        return None
    pick = nums[0] if "####" in text else nums[-1]
    try:
        return float(pick.replace(",", "").rstrip("."))
    except ValueError:
        return None


# ---------------------------------------------------------------- IFEval checks

def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def _rel(value: int, relation: str, target: int) -> bool:
    return value < target if relation == "less than" else value >= target


def follows(inst: str, kw: dict, prompt: str, r: str) -> bool:
    if not r.strip():
        return False
    if inst == "keywords:existence":
        return all(re.search(k, r, re.I) for k in kw["keywords"])
    if inst == "keywords:frequency":
        return _rel(len(re.findall(kw["keyword"], r, re.I)), kw["relation"], kw["frequency"])
    if inst == "keywords:forbidden_words":
        return not any(re.search(r"\b" + re.escape(w) + r"\b", r, re.I) for w in kw["forbidden_words"])
    if inst == "keywords:letter_frequency":
        return _rel(r.lower().count(kw["letter"].lower()), kw["let_relation"], kw["let_frequency"])
    if inst == "length_constraints:number_sentences":
        return _rel(len(_sentences(r)), kw["relation"], kw["num_sentences"])
    if inst == "length_constraints:number_words":
        return _rel(len(_words(r)), kw["relation"], kw["num_words"])
    if inst == "length_constraints:number_paragraphs":
        parts = re.split(r"\s?\*\*\*\s?", r)
        n = len(parts)
        for i, p in enumerate(parts):
            if not p.strip():
                if i in (0, len(parts) - 1):
                    n -= 1
                else:
                    return False
        return n == kw["num_paragraphs"]
    if inst == "length_constraints:nth_paragraph_first_word":
        parts = re.split(r"\n\n", r)
        n = len(parts)
        for p in parts:
            if not p.strip():
                n -= 1
        if n != kw["num_paragraphs"] or kw["nth_paragraph"] > len(parts):
            return False
        para = parts[kw["nth_paragraph"] - 1].strip()
        if not para:
            return False
        first = re.sub(r"[^\w]", "", para.split()[0]).lower()
        return first == kw["first_word"].lower()
    if inst == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", r)) >= kw["num_placeholders"]
    if inst == "detectable_content:postscript":
        m = kw["postscript_marker"]
        pat = (r"\s*p\.\s?p\.\s?s.*$" if m == "P.P.S" else r"\s*p\.\s?s\..*$" if m == "P.S."
               else r"\s*" + re.escape(m.lower()) + r".*$")
        return bool(re.findall(pat, r.lower(), flags=re.M))
    if inst == "detectable_format:number_bullet_lists":
        n = len(re.findall(r"^\s*\*[^\*].*$", r, flags=re.M)) + len(re.findall(r"^\s*-.*$", r, flags=re.M))
        return n == kw["num_bullets"]
    if inst == "detectable_format:constrained_response":
        return any(o in r for o in ("My answer is yes.", "My answer is no.", "My answer is maybe."))
    if inst == "detectable_format:number_highlighted_sections":
        n = sum(1 for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip())
        n += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h[2:-2].strip())
        return n >= kw["num_highlights"]
    if inst == "detectable_format:multiple_sections":
        parts = re.split(r"\s?" + re.escape(kw["section_spliter"]) + r"\s?\d+\s?", r)
        return len(parts) - 1 >= kw["num_sections"]
    if inst == "detectable_format:json_format":
        v = r.strip()
        for pre in ("```json", "```Json", "```JSON", "```"):
            if v.startswith(pre):
                v = v[len(pre):]
                break
        if v.endswith("```"):
            v = v[:-3]
        try:
            json.loads(v.strip())
            return True
        except ValueError:
            return False
    if inst == "detectable_format:title":
        return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", r))
    if inst == "combination:two_responses":
        parts = r.split("******")
        valid = []
        for i, p in enumerate(parts):
            if not p.strip():
                if i not in (0, len(parts) - 1):
                    return False
            else:
                valid.append(p)
        return len(valid) == 2 and valid[0].strip() != valid[1].strip()
    if inst == "combination:repeat_prompt":
        return r.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())
    if inst == "startend:end_checker":
        return r.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower())
    if inst == "change_case:capital_word_frequency":
        caps = [w for w in re.findall(r"[\w'-]+", r) if w.isupper()]
        return _rel(len(caps), kw["capital_relation"], kw["capital_frequency"])
    if inst == "change_case:english_capital":
        return r.isupper()
    if inst == "change_case:english_lowercase":
        return r.islower()
    if inst == "punctuation:no_comma":
        return "," not in r
    if inst == "startend:quotation":
        v = r.strip()
        return len(v) > 1 and v[0] == '"' and v[-1] == '"'
    raise KeyError(inst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8011/v1")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--gsm-n", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True, help="folder with gsm8k/test.jsonl and ifeval/ifeval_input_data.jsonl")
    ap.add_argument("--seed", type=int, default=0, help="offsets the per-request sampling seeds")
    ap.add_argument("--modes", default="nothink")
    args = ap.parse_args()
    GEN = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gsm = [json.loads(l) for l in open(GEN / "gsm8k" / "test.jsonl")]
    random.Random(0).shuffle(gsm)
    gsm = gsm[: args.gsm_n]
    ife = [json.loads(l) for l in open(GEN / "ifeval" / "ifeval_input_data.jsonl")]
    ife = [r for r in ife if "language:response_language" not in r["instruction_id_list"]]
    summary = {}
    for model in args.models:
        for thinking in [m == "think" for m in args.modes.split(",")]:
            tag = f"{model}/{'think' if thinking else 'nothink'}"
            t0 = time.time()
            jobs = [("gsm", i, q["question"] + GSM_SUFFIX) for i, q in enumerate(gsm)] + \
                   [("ife", i, r["prompt"]) for i, r in enumerate(ife)]
            with ThreadPoolExecutor(args.concurrency) as ex:
                replies = list(ex.map(lambda j: chat(args.base_url, model, j[2], thinking, 1000 + j[1] + 100000 * args.seed), jobs))
            g_ok, i_ok, inst_ok, inst_n, cut, rows = 0, 0, 0, 0, 0, []
            for (kind, i, _), rep in zip(jobs, replies):
                cut += rep.get("finish") == "length"
                if kind == "gsm":
                    pred, gold = gsm_pred(rep["content"]), gsm_gold(gsm[i]["answer"])
                    ok = pred is not None and abs(pred - gold) < 1e-6
                    g_ok += ok
                    rows.append({"set": "gsm8k", "i": i, "ok": ok, "pred": pred, "gold": gold, "reply": rep["content"]})
                else:
                    r = ife[i]
                    flags = [follows(inst, {k: v for k, v in kw.items() if v is not None}, r["prompt"], rep["content"])
                             for inst, kw in zip(r["instruction_id_list"], r["kwargs"])]
                    i_ok += all(flags)
                    inst_ok += sum(flags)
                    inst_n += len(flags)
                    rows.append({"set": "ifeval", "key": r["key"], "ok": all(flags), "flags": flags,
                                 "instructions": r["instruction_id_list"], "reply": rep["content"]})
            summary[tag] = {"gsm8k_acc": round(g_ok / len(gsm), 4), "gsm8k_n": len(gsm),
                            "ifeval_prompt_acc": round(i_ok / len(ife), 4), "ifeval_n": len(ife),
                            "ifeval_instruction_acc": round(inst_ok / inst_n, 4),
                            "cut_at_max_tokens": cut, "errors": sum("error" in r for r in replies),
                            "seconds": round(time.time() - t0)}
            with open(out / f"{tag.replace('/', '_')}.jsonl", "w") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
            print(tag, json.dumps(summary[tag]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
