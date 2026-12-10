"""Where our models land against the Matbench leaderboard (two tasks), with eligibility marked.

    python3 -I plot_leaderboard.py ROOT    -> ROOT/figures/leaderboard_position.png (+ .svg)

Leaderboard rows: top 3 of each task (5-split means, leaderboard_2026-12-08/csv) plus DFT-Stack (Matbench PR #372,
closed because its DFT lookup is not allowed for composition-only tasks). Our rows: fold-0 test scores from
runs/sft_eval/scores.json; a model appears only once it has been scored.
Filled dot = eligible under Matbench's rules; hollow dot + * = uses inputs Matbench excludes.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GREY, BLUE = "#8c8c8c", "#257de0"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

LEADER = {  # task -> [(label, value, eligible)]
    "gap": [("XStack (#1)", 0.2773, True), ("Darwin (#2)", 0.2865, True), ("TabPFN-HYD (#3)", 0.3171, True),
            ("DFT-Stack, PR #372 DFT version (not accepted)", 0.235, False)],
    "metal": [("Darwin (#1)", 0.9598, True), ("XStack (#2)", 0.9433, True), ("AMMExpress (#3)", 0.9209, True),
              ("DFT-Stack, PR #372 DFT version (not accepted)", 0.955, False)],
}
# Our Matbench entry: mean of all 5 splits as Matbench's record step scores it (RESULTS_2026-12-09_matbench_submission.md)
OFFICIAL = ("Ours: formula only (Matbench entry)", 0.3241, 0.9185)
OURS = [  # (scores.json tag, label, eligible): split 0 only
    ("v1e2", "Ours v1: + Materials Project hint", False),
    ("v2ae2", "Ours v2a: + 4 DFT hints", False),
    ("v2be2", "Ours v2b: + literature data", False),
    ("v2ce3", "Ours v2c: + metal-first, 3 epochs", False),
]


def panel(ax, rows, title, xlabel, lower_better):
    rows = sorted(rows, key=lambda r: r[1], reverse=not lower_better)
    for i, (label, v, ok, ours, split0) in enumerate(rows):
        y = len(rows) - 1 - i
        c = BLUE if ours else GREY
        ax.plot([v], [y], "o", ms=10, mec=c, mfc=c if ok else "white", mew=2, zorder=3)
        val = f"{v:.3f}" + ("" if ok else " *") + (" †" if split0 else "")
        ax.annotate(val, (v, y), xytext=(10, 0), textcoords="offset points", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=10, color=INK)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.set_xlabel(xlabel, fontsize=10, color=INK2)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK2, labelsize=9)
    lo, hi = min(r[1] for r in rows), max(r[1] for r in rows)
    pad = (hi - lo) * 0.08
    ax.set_xlim(lo - pad, hi + pad * 3.2)


def main(root):
    root = Path(root)
    sc = json.load(open(root / "runs/sft_eval/scores.json"))
    rows = {"gap": [(l, v, ok, False, False) for l, v, ok in LEADER["gap"]],
            "metal": [(l, v, ok, False, False) for l, v, ok in LEADER["metal"]]}
    rows["gap"].append((OFFICIAL[0], OFFICIAL[1], True, True, False))
    rows["metal"].append((OFFICIAL[0], OFFICIAL[2], True, True, False))
    for tag, label, ok in OURS:
        if tag in sc:
            rows["gap"].append((label, sc[tag]["test_expt_gap"]["mae"], ok, True, True))
            rows["metal"].append((label, sc[tag]["test_expt_is_metal"]["bacc"], ok, True, True))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"wspace": 0.95})
    fig.subplots_adjust(top=0.78)
    panel(axes[0], rows["gap"], "Band gap: matbench_expt_gap", "Mean absolute error (eV), lower is better", True)
    panel(axes[1], rows["metal"], "Metal or non-metal: matbench_expt_is_metal", "Balanced accuracy, higher is better", False)
    axes[0].invert_xaxis()  # best (lowest error) to the right, like the accuracy panel
    fig.suptitle("Our Matbench entry (formula only, all 5 splits) ranks 4th on band gap and 4th on metal balanced accuracy "
                 "(2nd of 5 on probability ROC AUC, 0.974).\nWith DFT hints (split 0 only) it would rank 1st on band gap "
                 "and 2nd on metal, but Matbench excludes those inputs",
                 x=0.01, ha="left", fontsize=12.5, color=INK, y=0.99)
    legend = [plt.Line2D([], [], ls="", marker="o", ms=9, mec=GREY, mfc=GREY, mew=2, label="Matbench leaderboard"),
              plt.Line2D([], [], ls="", marker="o", ms=9, mec=BLUE, mfc=BLUE, mew=2, label="Ours"),
              plt.Line2D([], [], ls="", marker="o", ms=9, mec=INK2, mfc="white", mew=2, label="* Not eligible on Matbench")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.005, 0.91), ncol=3, frameon=False, fontsize=9.5,
               columnspacing=2.0, handletextpad=0.4)
    fig.text(0.01, 0.0,
             "* Uses inputs Matbench's composition-only tasks exclude: DFT band gaps looked up per compound, and for v2b/v2c "
             "9,113 extra measured gaps from the literature (Dong & Cole 2022).\n"
             "   DFT-Stack: Matbench did not accept the DFT lookup in PR #372; it was merged without it, as XStack.   "
             "† Test split 0 of 5 only (921 / 985 compounds). Our entry and the leaderboard: mean of all 5 splits.   "
             "Leaderboard as of 8 Dec 2026; metal ranks combine both of its versions.",
             fontsize=8.5, color=INK2, ha="left", va="top")
    out = root / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "leaderboard_position.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(out / "leaderboard_position.svg", bbox_inches="tight", facecolor="white")
    print(out / "leaderboard_position.png")


if __name__ == "__main__":
    main(sys.argv[1])
