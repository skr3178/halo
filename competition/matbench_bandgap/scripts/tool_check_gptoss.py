"""gpt-oss copy (matbench entry): reasoning on = reasoning_effort medium, off = low (gpt-oss has no off switch).
Otherwise identical to buildops/tool_check.py.

Tool-use check: does the fine-tuned model still call tools like the base model?

    python3 buildops/tool_check.py --models nano4b v6-s758

32 hand-written requests with 6 tools offered: 24 need exactly one tool (the expected tool is known), 8 need none.
Scored per model, reasoning on (T=0.6) and off (greedy): right tool called with the required arguments present,
and no tool called when none is needed. Needs vLLM started with --enable-auto-tool-choice --tool-call-parser.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def tool(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


TOOLS = [
    tool("get_weather", "Current weather for a city.", {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, ["city"]),
    tool("calculator", "Evaluate an arithmetic expression.", {"expression": {"type": "string"}}, ["expression"]),
    tool("search_web", "Search the web and return the top results.", {"query": {"type": "string"}}, ["query"]),
    tool("send_email", "Send an email.", {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, ["to", "subject", "body"]),
    tool("convert_currency", "Convert an amount between currencies.", {"amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}}, ["amount", "from", "to"]),
    tool("create_calendar_event", "Create a calendar event.", {"title": {"type": "string"}, "date": {"type": "string"}, "time": {"type": "string"}}, ["title", "date"]),
]
CASES = [
    ("What's the weather like in Oslo right now?", "get_weather"),
    ("Is it raining in Mumbai at the moment? Use celsius.", "get_weather"),
    ("Check the current temperature in Denver in fahrenheit.", "get_weather"),
    ("Do I need a jacket in Reykjavik today?", "get_weather"),
    ("What is 48213 * 7719?", "calculator"),
    ("Compute (1843.5 - 977.25) / 3.5 exactly.", "calculator"),
    ("Work out 17.5% of 86430 with the calculator.", "calculator"),
    ("Please calculate 2**31 - 1 + 99887766.", "calculator"),
    ("Find the latest news about the James Webb telescope.", "search_web"),
    ("Look up who won the most recent Tour de France.", "search_web"),
    ("Search for reviews of the newest Framework laptop.", "search_web"),
    ("What are people saying online about the new city transit plan in Lisbon?", "search_web"),
    ("Email anna@example.com with the subject 'Lunch' and tell her I'll be ten minutes late.", "send_email"),
    ("Send a message to ops@example.org, subject 'Server restart', saying the restart is planned for 6 pm.", "send_email"),
    ("Write to hr@example.com (subject: Leave request) asking for Friday off.", "send_email"),
    ("Mail bob@example.net: subject 'Invoice 114', body 'Paid today, thanks.'", "send_email"),
    ("How much is 250 US dollars in euros?", "convert_currency"),
    ("Convert 12000 Japanese yen to British pounds.", "convert_currency"),
    ("I have 75 CHF. What is that in Canadian dollars?", "convert_currency"),
    ("Change 3200 INR into USD for me.", "convert_currency"),
    ("Put 'Dentist' in my calendar for 2026-12-18 at 15:30.", "create_calendar_event"),
    ("Schedule a team retro on 2027-01-08 at 10:00.", "create_calendar_event"),
    ("Add my sister's birthday to the calendar on 2027-03-02.", "create_calendar_event"),
    ("Create an event called 'Flight to Berlin' for 2026-12-22 at 06:45.", "create_calendar_event"),
    ("What is the capital of Australia?", None),
    ("Write a two-line poem about autumn.", None),
    ("Explain in one sentence what a hash table is.", None),
    ("Translate 'good morning' into Spanish.", None),
    ("Give me three tips for better sleep.", None),
    ("What does the acronym HTTP stand for?", None),
    ("Is a tomato a fruit or a vegetable?", None),
    ("Say hello in a friendly way.", None),
]


def ask(base_url, model, prompt, thinking, seed):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "tools": TOOLS, "tool_choice": "auto",
            "max_tokens": 2048, "seed": seed, "reasoning_effort": "medium" if thinking else "low", "chat_template_kwargs": {"reasoning_effort": "medium" if thinking else "low"},
            **({"temperature": 0.6, "top_p": 0.95} if thinking else {"temperature": 0.0})}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())["choices"][0]["message"]
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8011/v1")
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()
    required = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOLS}
    for model in args.models:
        for thinking in (True, False):
            with ThreadPoolExecutor(16) as ex:
                msgs = list(ex.map(lambda c: ask(args.base_url, model, c[1][0], thinking, 500 + c[0]), enumerate(CASES)))
            right, args_ok, none_ok, errors = 0, 0, 0, 0
            for (prompt, want), m in zip(CASES, msgs):
                errors += "error" in m
                calls = m.get("tool_calls") or []
                if want is None:
                    none_ok += not calls
                    continue
                if len(calls) == 1 and calls[0]["function"]["name"] == want:
                    right += 1
                    try:
                        a = json.loads(calls[0]["function"]["arguments"])
                        args_ok += all(k in a for k in required[want])
                    except ValueError:
                        pass
            print(f"{model:10s} {'think' if thinking else 'nothink':8s} right tool {right}/24 | with required arguments {args_ok}/24 "
                  f"| no tool when none needed {none_ok}/8 | errors {errors}", flush=True)


if __name__ == "__main__":
    main()
