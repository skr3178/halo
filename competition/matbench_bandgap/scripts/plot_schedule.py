"""Schedule picture for the Matbench entry (status as of the time given).  python3 -I plot_schedule.py ROOT"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, RULE, BAND = "#191919", "#666666", "#dddddd", "#f4f6f9"
STATUS = {  # label, colour, marker (status always shown as text + marker, never colour alone)
    "done": ("Done", "#008a17", "✓"), "run": ("Running", "#257de0", "●"),
    "go": ("Needs your go", "#b35c00", "◆"), "plan": ("Planned", "#8c8c8c", "○"), "opt": ("Optional", "#8c8c8c", "○"),
}
ROWS = [  # (when, step, detail, cost, status, group)
    ("9 Dec, now", "Round 1, test training 1 of 3: F1", "formula only + metal-first answers + 3 epochs: no gain", "~$3", "done", 1),
    ("", "Round 1, test training 2 of 3: F2", "formula only + element properties: worse on validation", "~$3", "done", 1),
    ("", "Round 1, test training 3 of 3: F3", "band-gap-only model on all band-gap rows: no clear gain", "~$1", "done", 1),
    ("", "Install matbench + pymatgen", "532 MB scratch environment", "$0", "done", 0),
    ("", "Submission pipeline", "split runner, metal probabilities, Matbench record step (matches our score)", "$0", "done", 0),
    ("16:32", "Pick the Round 1 winner", "none beats the baseline: submit the baseline recipe (formula only, 2 epochs)", "$0", "done", 0),
    ("Next", "Train the baseline on splits 1-4", "both tasks; plus split-0 rescore with probabilities", "~$8.30", "go", 0),
    ("Tonight / 10 Dec", "Package + Matbench's official test", "info.json, folder, show you the pull-request text", "$0", "plan", 0),
    ("10 Dec", "Open the Matbench pull request", "public, under your GitHub account", "$0", "go", 0),
    ("10-13 Dec", "Halo work on the same model", "averaging ~$1, GRPO pilot ~$3-5 (optional), replay + skills check ~$3", "$7-9", "plan", 0),
    ("After 14 Dec", "Updated Matbench version", "only if the Halo improvements beat it; local GPU", "$0", "opt", 0),
]


def esc(t):
    return t.replace("$", r"\$")  # no math mode in plain text


def main(root, asof):
    fig, ax = plt.subplots(figsize=(14, 6.4))
    ax.set_axis_off()
    cols = [0.0, 0.13, 0.62, 0.70]
    heads = ["When", "Step", "Cost", "Status"]
    y0, dy = 0.90, 0.071
    for x, h in zip(cols, heads):
        ax.text(x, y0 + 0.045, h, fontsize=11, color=INK2, weight="bold", transform=ax.transAxes)
    ax.plot([0, 1], [y0 + 0.03, y0 + 0.03], color=INK2, lw=1, transform=ax.transAxes)
    first_g = next(i for i, r in enumerate(ROWS) if r[5] == 1)
    last_g = max(i for i, r in enumerate(ROWS) if r[5] == 1)
    ax.add_patch(plt.Rectangle((-0.005, y0 - (last_g + 1) * dy + 0.012), 1.0, (last_g - first_g + 1) * dy,
                               color=BAND, transform=ax.transAxes, zorder=0))
    ax.text(0.995, y0 - first_g * dy - 0.002, "Round 1 = F1 + F2 + F3", ha="right", va="top", fontsize=9,
            color=INK2, style="italic", transform=ax.transAxes)
    for i, (when, step, detail, cost, st, g) in enumerate(ROWS):
        y = y0 - i * dy - 0.025
        ax.text(cols[0], y, when, fontsize=10.5, color=INK, va="center", transform=ax.transAxes)
        ax.text(cols[1], y + 0.012, esc(step), fontsize=10.5, color=INK, va="center", transform=ax.transAxes)
        ax.text(cols[1], y - 0.017, esc(detail), fontsize=9, color=INK2, va="center", transform=ax.transAxes)
        ax.text(cols[2], y, esc(cost), fontsize=10.5, color=INK, va="center", transform=ax.transAxes)
        lab, col, mk = STATUS[st]
        ax.text(cols[3], y, f"{mk}  {lab}", fontsize=10.5, color=col, va="center", weight="bold", transform=ax.transAxes)
        ax.plot([0, 1], [y - 0.036, y - 0.036], color=RULE, lw=0.8, transform=ax.transAxes)
    ax.set_title(f"Matbench entry: schedule and status ({asof})", loc="left", fontsize=13.5, color=INK, pad=14)
    fig.text(0.125, 0.085, esc("Spent on Matbench today: ~$19 (incl. Round 1). Still to spend to 14 Dec: ~$11-20. "
             "Modal grant: $131 left at the 8 Dec check, shared with the main entry.   Status runs: "
             "Round 1 results: RESULTS_2026-12-09_v2_round1.md."), fontsize=9, color=INK2)
    out = Path(root) / "figures/schedule.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1], "9 Dec 2026, 16:45 IST")
