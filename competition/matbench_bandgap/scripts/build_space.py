"""Render WRITEUP_DRAFT.md into a static HF Space folder (index.html, style.css, README.md). HTML comments are dropped.

    python3 competition/matbench_bandgap/scripts/build_space.py OUT_DIR
"""
import re
import sys
from pathlib import Path

import markdown

here = Path(__file__).resolve().parents[1]
md = re.sub(r"<!--.*?-->", "", (here / "WRITEUP_DRAFT.md").read_text(), flags=re.S)
title = md.lstrip().splitlines()[0].lstrip("# ").strip()
body = markdown.markdown(md, extensions=["tables", "fenced_code"])
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
(out / "index.html").write_text(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<main>
{body}
</main>
</body>
</html>
""")
(out / "style.css").write_text("""body { margin: 0; background: #fafaf8; color: #1f2328; font: 16px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 40px 22px 80px; }
h1 { font-size: 1.9rem; line-height: 1.25; margin: 0 0 .4rem; }
h2 { font-size: 1.3rem; margin: 2.2rem 0 .6rem; padding-bottom: .25rem; border-bottom: 1px solid #e3e3df; }
h3 { font-size: 1.05rem; margin: 1.5rem 0 .4rem; }
a { color: #0b5cad; }
table { border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: .92rem; display: block; overflow-x: auto; }
th, td { border: 1px solid #deded9; padding: 6px 10px; text-align: left; vertical-align: top; }
th { background: #f0f0ec; }
tr:nth-child(even) td { background: #f7f7f4; }
code { background: #efefeb; padding: 1px 5px; border-radius: 4px; font-size: .9em; }
pre { background: #1f2328; color: #f0f0f0; padding: 12px 14px; border-radius: 6px; overflow-x: auto; }
pre code { background: none; color: inherit; padding: 0; }
""")
(out / "README.md").write_text("""---
title: gpt-oss-20b band gaps (Halo)
emoji: 🔬
colorFrom: indigo
colorTo: green
sdk: static
pinned: false
license: apache-2.0
short_description: Halo ft-gpt-oss writeup - an LLM predicts band gaps
---
Writeup for the White Circle Halo Competition (track ft-gpt-oss). The page is index.html.
""")
print("built", out, len(body), "chars")
