"""Extra phrasings of the operator notes for TRAINING rows only, written by an open model on Nebius Token Factory.

    set -a; . ~/.nebius/token-factory.env; set +a; python3 buildops/paraphrase_notes.py --per-kind 24

Writes scratch/buildops_data/note_paraphrases.json: {kind: [template, ...]} with the same {n}/{usual} placeholders,
plus provenance. Evaluation items keep their original notes; the held-out phrasings stay held out: any paraphrase
too close to a held-out phrasing (word-set Jaccard >= 0.5) is dropped.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from notes import DATA, HELD_OUT_TEMPLATES, TEMPLATES  # noqa: E402

BASE_URL = "https://api.tokenfactory.nebius.com/v1"
MEANING = {
    "fewer_people": "only about {n} person per room will come in tomorrow instead of the usual {usual} (keep both placeholders)",
    "closed": "the building will be completely empty tomorrow, nobody comes in",
    "price_spike": "energy (electricity and gas) will cost about three times the normal price tomorrow",
    "carbon_alert": "tomorrow the grid is very carbon-intensive, so carbon emissions should count three times as much",
    "comfort_first": "tomorrow occupant comfort matters much more than energy cost",
}


def words(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))


def jaccard(a: str, b: str) -> float:
    A, B = words(a), words(b)
    return len(A & B) / max(1, len(A | B))


def ask(model: str, prompt: str, key: str) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 1.0, "max_tokens": 4000}
    req = urllib.request.Request(BASE_URL + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"]["content"] or ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--per-kind", type=int, default=24)
    args = ap.parse_args()
    key = os.environ.get("NEBIUS_API_KEY")
    if not key:
        sys.exit("NEBIUS_API_KEY is not set (source ~/.nebius/token-factory.env)")
    out, usage = {}, {}
    for kind, (_, _, examples) in TEMPLATES.items():
        prompt = (
            f"Write {args.per_kind + 6} different short notes that a building manager might leave for the facilities "
            f"team about tomorrow. Every note must say that {MEANING[kind]}. Vary the reason, the tone (formal, terse, "
            "chatty, an email line, a ticket), the length (one or two sentences) and the wording. Do not tell the team "
            "what settings to use. "
            + ("Use the literal placeholders {n} and {usual} for the two numbers. " if kind == "fewer_people" else
               "Do not use any placeholders or numbers of people. ")
            + "Examples of the style:\n- " + "\n- ".join(examples)
            + "\nReturn only a JSON list of strings."
        )
        t0 = time.time()
        text = ask(args.model, prompt, key)
        m = re.search(r"\[.*\]", text, re.S)
        cands = json.loads(m.group(0)) if m else []
        keep = []
        for c in cands:
            c = " ".join(str(c).split())
            if kind == "fewer_people" and not ("{n}" in c and "{usual}" in c):
                continue
            if kind != "fewer_people" and "{" in c:
                continue
            if jaccard(c, HELD_OUT_TEMPLATES[kind]) >= 0.5 or any(jaccard(c, k) >= 0.8 for k in keep + examples):
                continue
            keep.append(c)
        out[kind] = keep[: args.per_kind]
        usage[kind] = {"returned": len(cands), "kept": len(out[kind]), "seconds": round(time.time() - t0, 1)}
        print(kind, usage[kind], flush=True)
    path = DATA / "note_paraphrases.json"
    path.write_text(json.dumps({"model": f"nebius-token-factory: {args.model}", "date": time.strftime("%Y-%m-%d"),
                                "usage": usage, "paraphrases": out}, indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
