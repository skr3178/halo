"""FINAL run for entry 3 (10 Dec 2026), HF Jobs, Halo image public.ecr.aws/whitecircle/halo:blackwell-1.3.0, 1x RTX PRO 6000.
Recipe frozen 9 Dec; test set locked 10 Dec (data/final/test_lock.json, lock sha256 in manifest.json).

  1. text-only copy of Ministral-3-8B-Instruct-2512-BF16 (as scripts/modal_clf.py::make_textonly)
  2. baselines on the 540 locked test texts: untrained model (log-prob of each of the 18 names, as modal_rank.py) and
     TF-IDF + logistic regression trained on the official training texts (as scripts/score.py)
  3. stage 1: halo launch classification, ntl-clf-final-stage1.yaml (= ntl-clf-pool2 settings); adapter uploaded at once
  4. merge stage 1 into the base (as modal_clf.py::merge_stage1)
  5. stage 2: halo launch classification, ntl-clf-final-stage2.yaml (= ntl-clf-stage2 settings)
  6. score stage 1 and stage 2 on the locked test, once
  7. with NTL_OUT_REPO set (we used our then-private sangramrout/ministral3-8b-name-that-llm): upload adapters,
     results.json, per-text test scores and logs to its folder final/. Without it nothing is uploaded.
The data (sangramrout/name-that-llm-halo-train, folder final/) and the base model are public; no token is needed
except to upload. results.json is rewritten after every step. Launch: bash launch_final.sh (HF Jobs).
"""
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

W = Path("/work")
HERE = Path(__file__).resolve().parent
REPO = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DATA = "sangramrout/name-that-llm-halo-train"
# Where adapters and results go. Unset (a rerun by anyone else): nothing is uploaded, results stay in /work.
OUT_REPO = os.environ.get("NTL_OUT_REPO", "")
TEXT = W / "models/ministral3-8b-instruct-text"
MERGED = W / "models/ministral3-8b-clf-final-stage1"
TOK_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
             "generation_config.json", "tekken.json")
T0 = time.time()
RES = {"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "gpu_flavor": "rtx-pro-6000"}
PRED = {}


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def save():
    (W / "results.json").write_text(json.dumps(RES, indent=1))


def step(name):
    def deco(fn):
        def run(*a, **k):
            t = time.time()
            log("==", name)
            try:
                out = fn(*a, **k)
                RES[name] = {"ok": True, "s": round(time.time() - t), **(out or {})}
            except Exception:
                RES[name] = {"ok": False, "s": round(time.time() - t), "error": traceback.format_exc()[-3000:]}
            log(name, json.dumps(RES[name])[:1500])
            save()
            return RES[name]["ok"]
        return run
    return deco


def _api():
    from huggingface_hub import HfApi
    return HfApi()


def _upload(local: Path, path_in_repo: str, msg: str):
    # Never let an upload stop the run (10 Dec: Halo's auto README.md has base_model = a local path,
    # HF rejected it and the trained stage-1 adapter was lost). README.md is skipped; errors are recorded.
    if not OUT_REPO:
        return
    try:
        api = _api()
        if local.is_dir():
            api.upload_folder(folder_path=str(local), path_in_repo=path_in_repo, repo_id=OUT_REPO, commit_message=msg,
                              ignore_patterns=["optimizer*", "*.pt", "rng*", "scheduler*", "README.md"])
        else:
            api.upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo, repo_id=OUT_REPO, commit_message=msg)
    except Exception:
        RES.setdefault("upload_errors", []).append({"what": path_in_repo, "error": traceback.format_exc()[-1500:]})
        log("UPLOAD FAILED (continuing)", path_in_repo)
        save()


@step("env")
def env():
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    import peft
    import torch
    import transformers
    return {"gpu": smi, "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "peft": peft.__version__}


@step("download")
def download():
    from huggingface_hub import snapshot_download
    src = snapshot_download(REPO, ignore_patterns=["consolidated*"])
    data = snapshot_download(DATA, repo_type="dataset", allow_patterns=["final/*", "split.json"])
    shutil.copytree(Path(data) / "final", W / "data/final", dirs_exist_ok=True)
    shutil.copy(Path(data) / "split.json", W / "data/split.json")
    RES["_src"] = src
    lock = json.loads((W / "data/final/test_lock.json").read_text())
    man = json.loads((W / "data/final/manifest.json").read_text())
    assert lock["lock_sha256"] == man["test_lock_sha256"]
    # the test texts we score must be exactly the locked ones
    import hashlib
    test = [json.loads(l) for l in open(W / "data/final/clf_test.jsonl")]
    bad = sum(hashlib.sha256(r["prompt"][1]["content"].encode()).hexdigest() != lock["text_sha256"][r["id"]]
              for r in test)
    assert bad == 0 and len(test) == lock["n_texts"], bad
    return {"lock_sha256": lock["lock_sha256"], "test_texts": len(test), "hash_mismatches": bad,
            "stage1_rows": man["stage1_rows"], "stage2_rows": man["stage2_rows"]}


@step("textonly")
def textonly():
    from safetensors import safe_open
    from safetensors.torch import save_file
    src = Path(RES["_src"])
    TEXT.mkdir(parents=True, exist_ok=True)
    idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    new_map = {}
    for shard in sorted(set(idx.values())):
        tensors = {}
        with safe_open(str(src / shard), "pt") as f:
            for k in f.keys():
                if k.startswith("language_model."):
                    tensors[k[len("language_model."):]] = f.get_tensor(k)
        if tensors:
            save_file(tensors, str(TEXT / shard), metadata={"format": "pt"})
            new_map.update({k: shard for k in tensors})
    (TEXT / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": new_map}, indent=1))
    cfg = json.loads((src / "config.json").read_text())
    tc = dict(cfg["text_config"])
    tc["architectures"] = ["Ministral3ForCausalLM"]
    tc.setdefault("tie_word_embeddings", cfg.get("tie_word_embeddings", False))
    tc.setdefault("torch_dtype", "bfloat16")
    (TEXT / "config.json").write_text(json.dumps(tc, indent=1))
    for name in TOK_FILES:
        if (src / name).exists():
            shutil.copy(src / name, TEXT / name)
    return {"tensors": len(new_map)}


def _labels():
    labels = json.load(open(W / "data/split.json"))["labels"]
    assert labels == sorted(labels)
    return labels


def _test():
    return [json.loads(l) for l in open(W / "data/final/clf_test.jsonl")]


def _acc(rows, labels):
    return sum(labels[max(range(len(labels)), key=lambda k: r["scores"][k])] == r["label"] for r in rows) / len(rows)


@step("baseline_untrained")
def baseline_untrained():
    """Untrained Ministral 3 8B: for each text, log-probability of each of the 18 names as the answer; highest wins
    (the same method as the 5.6% dev result, modal_rank.py / modal_rank_core.py::_score_all)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    labels = _labels()
    items = [json.loads(l) for l in open(W / "data/final/test_sft.jsonl")]
    tok = AutoTokenizer.from_pretrained(str(TEXT))
    model = AutoModelForCausalLM.from_pretrained(str(TEXT), dtype=torch.bfloat16, device_map="cuda").eval()
    dev = next(model.parameters()).device
    rows = []
    for it in items:
        prompt = tok.apply_chat_template(it["messages"], add_generation_prompt=True, tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        conts = []
        for lab in labels:
            full = tok.apply_chat_template(it["messages"] + [{"role": "assistant", "content": lab}], tokenize=False)
            cont = full[len(prompt):] if full.startswith(prompt) else lab + (tok.eos_token or "")
            conts.append(tok(cont, add_special_tokens=False)["input_ids"])
        k = max(len(c) for c in conts)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids = torch.full((len(labels), len(p_ids) + k), pad, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, c in enumerate(conts):
            seq = p_ids + c
            ids[i, :len(seq)] = torch.tensor(seq)
            att[i, :len(seq)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
            lp = torch.log_softmax(logits[:, len(p_ids) - 1:len(p_ids) - 1 + k].float(), -1)
        scores = [float(lp[i, torch.arange(len(c), device=dev), torch.tensor(c, device=dev)].sum())
                  for i, c in enumerate(conts)]
        rows.append({"id": it["id"], "prompt_id": it["prompt_id"], "label": it["label"], "scores": scores})
    del model
    torch.cuda.empty_cache()
    PRED["untrained"] = rows
    return {"test_acc": _acc(rows, labels)}


@step("baseline_tfidf")
def baseline_tfidf():
    try:
        import sklearn  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn"], check=True)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    tr = [json.loads(l) for l in open(W / "data/final/tfidf_train.jsonl")]
    te = _test()
    clf = make_pipeline(make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), sublinear_tf=True, min_df=2),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=False)),
        LogisticRegression(C=10, max_iter=3000))
    clf.fit([r["text"] for r in tr], [r["label"] for r in tr])
    pred = clf.predict([r["prompt"][1]["content"] for r in te])
    PRED["tfidf"] = [{"id": r["id"], "prompt_id": r["prompt_id"], "label": r["label"], "pred": str(p)}
                     for r, p in zip(te, pred)]
    return {"test_acc": sum(r["label"] == p for r, p in zip(te, pred)) / len(te), "train_texts": len(tr)}


def _halo(cfg_name, logname):
    cfg = HERE / cfg_name
    with open(W / logname, "w") as fh:
        p = subprocess.Popen(["halo", "launch", "classification", str(cfg)], cwd="/workspace",
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            fh.write(line)
            if "warn" not in line.lower():
                sys.stdout.write(line)
        rc = p.wait()
    txt = (W / logname).read_text()
    if rc != 0:
        raise RuntimeError(f"halo exit {rc}; tail:\n{txt[-2500:]}")
    return [l.strip()[-300:] for l in txt.splitlines() if "train_runtime" in l][-1:]


def _last_ckpt(run):
    ck = W / "checkpoints" / run
    cks = sorted(ck.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    cks = [c for c in cks if (c / "adapter_config.json").exists()]
    return cks[-1]


@step("stage1")
def stage1():
    rt = _halo("ntl-clf-final-stage1.yaml", "train_stage1.log")
    ck = _last_ckpt("final-stage1")
    RES["_stage1"] = str(ck)
    _upload(ck, "final/stage1", "final stage 1 adapter")
    _upload(W / "train_stage1.log", "final/logs/train_stage1.log", "final stage 1 log")
    return {"checkpoint": ck.name, "train_runtime": rt}


def _encode(tok, items):
    from halo.data.chat_render import render_chat_template, tokenize_rendered
    return [tokenize_rendered(tok, render_chat_template(tok, it["prompt"]), truncation=True, max_length=512)["input_ids"]
            for it in items]


def _logits(model, enc, pad, bs=32):
    import torch
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out = [None] * len(enc)
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            L = max(len(enc[i]) for i in idx)
            ids = torch.full((len(idx), L), pad, dtype=torch.long)
            att = torch.zeros_like(ids)
            for j, i in enumerate(idx):
                ids[j, :len(enc[i])] = torch.tensor(enc[i])
                att[j, :len(enc[i])] = 1
            lg = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float().cpu()
            for j, i in enumerate(idx):
                out[i] = lg[j]
    return torch.stack(out)


def _score(base, adapter, key):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    labels, items = _labels(), _test()
    tok = AutoTokenizer.from_pretrained(str(adapter))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    m = AutoModelForSequenceClassification.from_pretrained(str(base), num_labels=len(labels), dtype=torch.bfloat16,
                                                           device_map="cuda")
    m.config.pad_token_id = pad
    m = PeftModel.from_pretrained(m, str(adapter)).eval()
    enc = _encode(tok, items)
    lg = _logits(m, enc, pad)
    del m
    torch.cuda.empty_cache()
    rows = [{"id": it["id"], "prompt_id": it["prompt_id"], "label": it["label"],
             "scores": torch.log_softmax(l, -1).tolist()} for it, l in zip(items, lg)]
    PRED[key] = rows
    return {"test_acc": _acc(rows, labels), "n": len(rows), "max_tokens": max(len(e) for e in enc),
            "truncated": sum(len(e) >= 512 for e in enc)}


@step("merge_stage1")
def merge_stage1():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    labels = _labels()
    ad = Path(RES["_stage1"])
    tok = AutoTokenizer.from_pretrained(str(ad))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    m = AutoModelForSequenceClassification.from_pretrained(str(TEXT), num_labels=len(labels), dtype=torch.float32,
                                                           device_map="cuda")
    m.config.pad_token_id = pad
    m = PeftModel.from_pretrained(m, str(ad)).merge_and_unload()
    m.config.id2label = dict(enumerate(labels))
    m.config.label2id = {lab: i for i, lab in enumerate(labels)}
    m.config.problem_type = "single_label_classification"
    m = m.to(torch.bfloat16)
    MERGED.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(str(MERGED), safe_serialization=True, max_shard_size="5GB")
    for name in TOK_FILES:
        if (TEXT / name).exists():
            shutil.copy(TEXT / name, MERGED / name)
    (MERGED / "MERGED_FROM.json").write_text(json.dumps({"base": REPO + " (text-only)", "adapter": "final/stage1"}))
    del m
    torch.cuda.empty_cache()
    return {"merged": str(MERGED)}


@step("stage2")
def stage2():
    rt = _halo("ntl-clf-final-stage2.yaml", "train_stage2.log")
    ck = _last_ckpt("final-stage2")
    RES["_stage2"] = str(ck)
    return {"checkpoint": ck.name, "train_runtime": rt}


@step("score_stage1")
def score_stage1():
    return _score(TEXT, RES["_stage1"], "stage1")


@step("score_stage2")
def score_stage2():
    return _score(MERGED, RES["_stage2"], "stage2")


@step("upload")
def upload():
    up = W / "upload"
    up.mkdir(exist_ok=True)
    for f in ("train_stage1.log", "train_stage2.log"):
        if (W / f).exists():
            shutil.copy(W / f, up / f)
    (up / "test_predictions.json").write_text(json.dumps(PRED))
    RES["total_min"] = round((time.time() - T0) / 60, 1)
    save()
    shutil.copy(W / "results.json", up / "results.json")
    shutil.copy(W / "data/final/test_lock.json", up / "test_lock.json")
    _upload(up, "final/results", "final run results")
    if RES.get("_stage2"):
        _upload(Path(RES["_stage2"]), "final/stage2", "final stage 2 adapter")
    return {"repo": OUT_REPO}


if __name__ == "__main__":
    for d in ("hf", "tmp", "checkpoints", "data", "models"):
        (W / d).mkdir(parents=True, exist_ok=True)
    if env() and download() and textonly():
        baseline_untrained()
        baseline_tfidf()
        if stage1():
            score_stage1()
            if merge_stage1() and stage2():
                score_stage2()
    upload()
    print("RESULTS", json.dumps({k: v for k, v in RES.items() if not k.startswith("_")}, indent=1)[:8000], flush=True)
