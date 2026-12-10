"""Entry 3 (Name that LLM on Ministral) progress chart: dev accuracy over time and against money spent.

Re-run after every new result (add a row to progress/results.csv and its cost to progress/spend.csv first):
    uv run --quiet --with matplotlib python -I scripts/progress_chart.py /media/skr/storage/kaggle/halo/ntl_pilot

Inputs
  progress/results.csv  one row per scored run: time (IST), rank_key (-> runs/rank/<rank_key>.json), label,
                        status (start | kept | dropped), gpu, note
  progress/spend.csv    spend events: time (IST), platform, usd, source, what. Cumulative spend at a result =
                        all events up to and including its time.
  progress/test.json    optional: the locked-test score of the final model (acc, lo, hi, n, label); drawn as a
                        separate marker on the spend panel, never mixed into the dev series
Outputs
  progress/progress.png  two panels sharing one accuracy axis: over time (overnight gap cut out), against spend
  progress/PROGRESS.md   the same numbers as a table (the chart's table view)
Accuracy and its 95% range are computed here from the per-text predictions (argmax of the 18 scores); the range
resamples the 30 dev prompts (2,000 draws, seed 0), since texts from one prompt are not independent.
"""
import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(sys.argv[1])
P = ROOT / "progress"
TFIDF = 0.337          # TF-IDF + logistic regression on the same split (RESULTS.md)
KAGGLE_SINGLE = 0.614  # best public single 8B on Kaggle (dhruvtibarewal Qwen3-8B; their CV, not our split)

# Reference palette (dataviz skill, light mode): one series hue + de-emphasis gray, text and chrome inks.
BLUE, GRAY = "#257de0", "#a8a8a8"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS})


def t(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M")


def acc_ci(path):
    d = json.load(open(path))
    labels = d["labels"]
    by = defaultdict(list)
    for r in d["rows"]:
        pred = max(range(len(labels)), key=r["scores"].__getitem__)
        by[r["prompt_id"]].append(labels[pred] == r["label"])
    ps = sorted(by)
    n = sum(len(v) for v in by.values())
    acc = sum(sum(v) for v in by.values()) / n
    rng = random.Random(0)
    draws = []
    for _ in range(2000):
        s = [by[rng.choice(ps)] for _ in ps]
        draws.append(sum(sum(v) for v in s) / sum(len(v) for v in s))
    draws.sort()
    return acc, draws[50], draws[1949], n, len(ps)


spend = [dict(r, t=t(r["time_ist"]), usd=float(r["usd"])) for r in csv.DictReader(open(P / "spend.csv"))]
runs = []
for r in csv.DictReader(open(P / "results.csv")):
    acc, lo, hi, n, nprompts = acc_ci(ROOT / "runs" / "rank" / f"{r['rank_key']}.json")
    when = t(r["time_ist"])
    runs.append(dict(r, t=when, acc=acc, lo=lo, hi=hi, n=n, nprompts=nprompts,
                     spent=sum(e["usd"] for e in spend if e["t"] <= when)))
runs.sort(key=lambda r: (r["t"], r["status"] != "start"))

# Best so far: the start, then every kept run; gain = points over the best before it.
best, best_prev = [], None
for r in runs:
    r["gain"] = None if best_prev is None or r["status"] == "start" else r["acc"] - best_prev
    if r["status"] in ("start", "kept"):
        best.append(r)
        best_prev = r["acc"]
total = sum(e["usd"] for e in spend)
last = best[-1]
TEST = json.load(open(P / "test.json")) if (P / "test.json").exists() else None

# ---- figure: [night] [day] | [spend], one y axis -------------------------------------------------------------
fig = plt.figure(figsize=(13.5, 6.2), dpi=150)
gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 2.6, 3.0], wspace=0.04, left=0.06, right=0.985, top=0.80, bottom=0.17)
a_n = fig.add_subplot(gs[0])
a_d = fig.add_subplot(gs[1], sharey=a_n)
gs_b = gs[2].subgridspec(1, 1)
a_s = fig.add_subplot(gs_b[0], sharey=a_n)
fig.subplots_adjust(wspace=0.04)
pos = a_s.get_position()
a_s.set_position([pos.x0 + 0.045, pos.y0, pos.width - 0.045, pos.height])  # air between the two panels

windows = [(a_n, t("2026-12-08 23:00"), t("2026-12-09 02:00")), (a_d, t("2026-12-09 14:30"), t("2026-12-09 20:30"))]
for ax in (a_n, a_d, a_s):
    ax.set_ylim(0, 0.75)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    for y, txt in ((TFIDF, "TF-IDF baseline, same split 33.7%"),
                   (KAGGLE_SINGLE, "best public single 8B on Kaggle ≈ 61% (their CV, not our split)")):
        ax.axhline(y, color=INK2, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
a_d.tick_params(labelleft=False)
a_d.spines["left"].set_visible(False)
a_s.tick_params(labelleft=False)
a_n.set_ylabel("Dev accuracy (540 texts, 30 unseen prompts)")

def draw(ax, xkey):
    xs = [r[xkey] for r in best] + ([t("2026-12-09 20:30")] if xkey == "t" else [total + 0.6])
    ys = [r["acc"] for r in best] + [last["acc"]]
    ax.step(xs, ys, where="post", color=BLUE, linewidth=2, solid_joinstyle="round", zorder=3)
    for r in runs:
        c = BLUE if r["status"] in ("start", "kept") else GRAY
        ax.plot([r[xkey], r[xkey]], [r["lo"], r["hi"]], color=c, linewidth=1.2, alpha=0.55, zorder=2,
                solid_capstyle="round")
        ax.plot(r[xkey], r["acc"], "o", markersize=8, color=c, markeredgecolor="white", markeredgewidth=2,
                zorder=4)

for ax, x0, x1 in windows:
    draw(ax, "t")
    ax.set_xlim(x0, x1)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1 if ax is a_n else 1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
for ax in (a_n, a_d):
    for lab in ax.get_xticklabels():
        lab.set_fontsize(9)
# Break marks between the two time windows.
kw = dict(color=AXIS, clip_on=False, linewidth=1)
a_n.spines["right"].set_visible(False)
for ax, xs in ((a_n, (1.0,)), (a_d, (0.0,))):
    for x in xs:
        ax.plot([x - 0.012 * (3 if ax is a_n else 1), x + 0.012 * (3 if ax is a_n else 1)], [-0.012, 0.012],
                transform=ax.transAxes, **kw)
a_n.text(1.0, -0.115, "overnight\ngap cut", transform=a_n.transAxes, ha="center", va="top", fontsize=8, color=INK2)
a_n.set_xlabel("8–9 Dec, IST", labelpad=14)
a_d.set_xlabel("9 Dec, IST", labelpad=14)

draw(a_s, "spent")
a_s.set_xlim(0, total + 1.5)
a_s.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:.0f}"))
a_s.set_xlabel(f"Money spent on this entry, cumulative (Modal + Brev + HF Jobs: ${total:.2f})", labelpad=8)
if TEST:
    a_s.plot([total, total], [TEST["lo"], TEST["hi"]], color=INK, linewidth=1.2, alpha=0.55, zorder=5)
    a_s.plot(total, TEST["acc"], "D", markersize=8, color=INK, markeredgecolor="white", markeredgewidth=1.5, zorder=6)
    a_s.annotate(f"{TEST['label']}:\n{TEST['acc']:.1%} on the\nlocked test", (total, TEST["acc"]), xytext=(-12, -62),
                 textcoords="offset points", ha="right", va="center", fontsize=9, color=INK, fontweight="bold")

# ---- direct labels: the start and the kept steps only ------------------------------------------------------
def lab(ax, r, text, dx, dy, ha="left"):
    ax.annotate(text, (r["t"], r["acc"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                fontsize=9.5, color=INK)

by_key = {r["rank_key"]: r for r in runs}
r0, r1, r2, r3 = (by_key[k] for k in ("ministral3_8b_raw", "ministral3_8b_ft", "clf_ministral3_8b_pool_ft",
                                     "clf_ministral3_8b_stage2_ft"))
lab(a_n, r0, f"untrained {r0['acc']:.1%}", -9, 12, ha="right")
lab(a_n, r1, f"SFT {r1['acc']:.1%}\n(+{100 * r1['gain']:.1f} pts)", -9, 22, ha="right")
lab(a_d, r2, f"classifier + 118k\npool texts {r2['acc']:.1%}\n(+{100 * r2['gain']:.1f} pts)", 10, -32)
lab(a_d, r3, f"+ stage 2\n{r3['acc']:.1%} (+{100 * r3['gain']:.1f})", -10, 30, ha="right")
a_d.annotate("tried and dropped:\n14B, 5 epochs, Base (Brev);\nclassifier without the pool",
             (by_key["ministral3_8b_base_ft"]["t"], 0.30), ha="left", va="top", fontsize=8.5, color=INK2,
             xytext=(-4, 0), textcoords="offset points")
a_d.text(1.0, TFIDF + 0.012, "TF-IDF baseline, same split: 33.7%", transform=a_d.get_yaxis_transform(),
         ha="right", fontsize=8.5, color=INK2)
a_d.text(0.02, KAGGLE_SINGLE + 0.015, "best public single 8B on Kaggle ≈ 61% (their CV, not our split)",
         transform=a_d.get_yaxis_transform(), ha="left", fontsize=8.5, color=INK2)

# Spend panel: points gained per dollar for each kept step (diminishing returns), labelled once each.
prev = best[0]
for r in best[1:]:
    usd = r["spent"] - (prev["spent"] if prev is not best[0] else 0.0)
    if prev is best[0]:
        usd = r["spent"]
    gain = 100 * (r["acc"] - prev["acc"])
    a_s.annotate(f"+{gain:.1f} pts for ${usd:.2f}\n= {gain / usd:.1f} pts per $", (r["spent"], r["acc"]),
                 xytext=(-10, 26 if r is not r2 else -40), textcoords="offset points", ha="right", va="center",
                 fontsize=9, color=INK)
    prev = r

# Legend (two series + reference lines), title, footnote.
from matplotlib.lines import Line2D  # noqa: E402

handles = [Line2D([], [], color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                  label="best so far (kept)"),
           Line2D([], [], color=GRAY, linewidth=0, marker="o", markersize=7, markeredgecolor="white",
                  label="tried and dropped"),
           *([Line2D([], [], color=INK, linewidth=0, marker="D", markersize=7, markeredgecolor="white",
                     label="locked test, final model")] if TEST else []),
           Line2D([], [], color=INK2, linewidth=1.2, alpha=0.6, label="95% range (resampling prompts)"),
           Line2D([], [], color=INK2, linewidth=0.9, linestyle=(0, (4, 3)), label="reference levels")]
a_s.legend(handles=handles, loc="lower right", frameon=False, fontsize=9)
fig.text(0.06, 0.945, f"Name that LLM on Ministral 3 8B: {last['acc']:.1%} dev accuracy"
         + (f", {TEST['acc']:.1%} on the locked test," if TEST else "") + f" for ${total:.0f} of compute",
         fontsize=15, fontweight="bold", color=INK)
fig.text(0.06, 0.895, f"+{100 * (last['acc'] - best[0]['acc']):.1f} points over the untrained model. Most of the "
         "gain came from data; later steps cost more per point.", fontsize=10.5, color=INK2)
fig.text(0.06, 0.03, "Spend: Modal from `modal billing report` (hourly, split by run time), "
         "Brev and HF Jobs from run time. Accuracy and ranges computed from the per-text predictions in runs/rank/. "
         f"Updated {datetime.now(ZoneInfo('Asia/Kolkata')):%d %b %H:%M} IST.", fontsize=8, color=INK2)
fig.savefig(P / "progress.png")

# ---- table view --------------------------------------------------------------------------------------------
lines = ["# Entry 3 progress (table view of progress.png)", "",
         "Generated by scripts/progress_chart.py from progress/results.csv, progress/spend.csv and runs/rank/.",
         "Accuracy on 540 dev texts (30 unseen prompts); 95% range from resampling prompts.", "",
         "| Time (IST) | Run | Status | Dev accuracy | 95% range | vs best before | Spent so far | GPU | Note |",
         "|---|---|---|---|---|---|---|---|---|"]
for r in runs:
    g = "" if r["gain"] is None else f"{100 * r['gain']:+.1f} pts"
    lines.append(f"| {r['time_ist']} | {r['label']} | {r['status']} | {r['acc']:.1%} | {r['lo']:.1%}–{r['hi']:.1%} "
                 f"| {g} | ${r['spent']:.2f} | {r['gpu']} | {r['note']} |")
if TEST:
    lines += ["", f"Locked test (final model, {TEST['n']} texts): {TEST['acc']:.1%}, 95% range {TEST['lo']:.1%}–{TEST['hi']:.1%}."]
by_platform = {}
for e in spend:
    by_platform[e['platform']] = by_platform.get(e['platform'], 0) + e['usd']
lines += ["", f"Total spent: ${total:.2f} (" + ", ".join(f"{k} ${v:.2f}" for k, v in by_platform.items()) + ").", "",
          "| Spend time (IST) | Platform | USD | Source | What |", "|---|---|---|---|---|"]
lines += [f"| {e['time_ist']} | {e['platform']} | {e['usd']:.2f} | {e['source']} | {e['what']} |" for e in spend]
(P / "PROGRESS.md").write_text("\n".join(lines) + "\n")
print(f"wrote {P / 'progress.png'} and {P / 'PROGRESS.md'}; best {last['label']} {last['acc']:.3f}; spent ${total:.2f}")
