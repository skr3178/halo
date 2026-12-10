"""Extract the leaderboard tables from saved Matbench per-task HTML pages (stdlib only).

    python3 -I parse_leaderboard.py RAW_DIR OUT_DIR
Writes OUT_DIR/<task>.csv (one file per table) and OUT_DIR/tables.json.
"""
import csv, json, sys
from html.parser import HTMLParser
from pathlib import Path


class Tables(HTMLParser):
    def __init__(self):
        super().__init__(); self.tables = []; self.headings = []; self.last_heading = ""
        self.in_cell = self.in_h = False; self.row = None; self.cell = ""; self.depth = 0; self.htext = ""
    def handle_starttag(self, tag, attrs):
        if tag in ("h1", "h2", "h3", "h4"):
            self.in_h = True; self.htext = ""
        if tag == "table":
            self.depth += 1
            if self.depth == 1:
                self.tables.append({"heading": self.last_heading, "rows": []})
        elif tag == "tr" and self.depth == 1:
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.in_cell = True; self.cell = ""
    def handle_endtag(self, tag):
        if tag in ("h1", "h2", "h3", "h4") and self.in_h:
            self.in_h = False; self.last_heading = " ".join(self.htext.split()).replace("¶", "").strip()
        if tag == "table":
            self.depth -= 1
        elif tag == "tr" and self.row is not None and self.depth == 1:
            if self.row: self.tables[-1]["rows"].append(self.row)
            self.row = None
        elif tag in ("td", "th") and self.in_cell:
            self.in_cell = False; self.row.append(" ".join(self.cell.split()))
    def handle_data(self, data):
        if self.in_cell: self.cell += data
        if self.in_h: self.htext += data


raw, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
allt = {}
for f in sorted(raw.glob("*.html")):
    task = f.stem.replace("matbench_v0.1_matbench_", "")
    p = Tables(); p.feed(f.read_text(errors="replace"))
    tabs = [t for t in p.tables if len(t["rows"]) > 1]
    allt[task] = tabs
    for i, t in enumerate(tabs):
        with open(out / f"{task}{'' if i == 0 else f'_{i + 1}'}.csv", "w", newline="") as fh:
            csv.writer(fh).writerows(t["rows"])
    print(task, [(t["heading"][:60], len(t["rows"]) - 1, t["rows"][0][:6]) for t in tabs])
(out / "tables.json").write_text(json.dumps(allt, indent=1))
