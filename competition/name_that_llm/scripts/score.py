"""Score runs/<run>/*.jsonl (accuracy, macro F1, company accuracy) next to a TF-IDF baseline on the same split.
    uv run --with scikit-learn --with pandas python -I scripts/score.py <ntl_pilot dir> <run>"""
import json, sys, difflib
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.metrics import f1_score

root, run = Path(sys.argv[1]), sys.argv[2]
split = json.loads((root / "data/split.json").read_text())
labels = split["labels"]
company = lambda s: s.split("-")[0].rstrip("0123456789.")


def parse(reply):
    r = (reply or "").strip().strip("`*\"' .").lower()
    if r in labels:
        return r
    hit = [l for l in labels if l in r]
    if hit:
        return max(hit, key=len)
    m = difflib.get_close_matches(r, labels, n=1, cutoff=0.0)
    return m[0] if m else labels[0]


def row(name, y, p, n_exact=None):
    acc = sum(a == b for a, b in zip(y, p)) / len(y)
    comp = sum(company(a) == company(b) for a, b in zip(y, p)) / len(y)
    return {"model": name, "acc": round(acc, 3), "macro_f1": round(f1_score(y, p, average="macro"), 3),
            "company_acc": round(comp, 3), "exact_label_reply": n_exact}


tr = pd.read_csv(root / "data/train.csv")
dev = tr[tr.prompt_id.isin(split["dev_prompts"])]
trn = tr[~tr.prompt_id.isin(split["dev_prompts"])]
clf = make_pipeline(make_union(
    TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), sublinear_tf=True, min_df=2),
    TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False)),
    LogisticRegression(C=10, max_iter=3000))
clf.fit(trn.text, trn.model)
out = [row("tfidf-logreg (same split)", list(dev.model), list(clf.predict(dev.text)))]
for f in sorted((root / "runs" / run).glob("*.jsonl")):
    rs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    y = [r["label"] for r in rs]
    p = [parse(r.get("reply")) for r in rs]
    exact = sum((r.get("reply") or "").strip() in labels for r in rs)
    out.append(row(f.stem, y, p, f"{exact}/{len(rs)}"))
print(pd.DataFrame(out).to_string(index=False))
