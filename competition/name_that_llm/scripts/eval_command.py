"""Name that LLM (ft-mistral): score a model on the locked test set (540 texts, 30 prompts, 18 authors).

    python3 competition/name_that_llm/scripts/eval_command.py --model <hub id or folder> --seed <seed>

Runs in Halo's training image (public.ecr.aws/whitecircle/halo:blackwell-1.3.0) on one GPU; installs nothing, needs no
token. Eval data is in the repo: competition/name_that_llm/eval_data (test_lock.json pins every text by sha256).

Two kinds of model, chosen from the model's config.json:
  * a classifier (architectures end in ForSequenceClassification), e.g. ours, sangramrout/ministral3-8b-name-that-llm:
    the 18-way score head picks the author; the text is rendered with Halo's chat rendering, max 512 tokens, exactly
    as in training.
  * a chat model, e.g. the base mistralai/Ministral-3-8B-Instruct-2512-BF16: the model is asked who wrote the text and
    each of the 18 names is scored by its log-probability as the reply; the highest wins. The base checkpoint is a
    vision-language model; its language-model weights are copied out first (text-only, as in training).

Scoring is argmax over fixed scores, no sampling: the seed is set and recorded but should not change the result.
Prints one line `ACCURACY <x>` and writes a JSON report (--out, default <temp dir>/eval_<model>_seed<seed>.json, outside the repo).
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # repo root: holds the halo package
EVAL = HERE.parent / "eval_data"
TOK_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
             "generation_config.json", "tekken.json")


def _jsonl(p):
    return [json.loads(line) for line in open(p)]


def load_eval():
    labels = json.load(open(EVAL / "labels.json"))
    lock = json.load(open(EVAL / "test_lock.json"))
    clf = _jsonl(EVAL / "clf_test.jsonl")
    gen = _jsonl(EVAL / "test_sft.jsonl")
    assert len(clf) == len(gen) == lock["n_texts"]
    for r in clf:  # every text must be the locked one
        assert hashlib.sha256(r["prompt"][1]["content"].encode()).hexdigest() == lock["text_sha256"][r["id"]], r["id"]
    assert [r["id"] for r in clf] == [r["id"] for r in gen]
    return labels, lock, clf, gen


def resolve(model):
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model, ignore_patterns=["consolidated*", "*.pth", "final/*", "stage1/*", "stage2/*", "dev_runs/*"]))


def textonly(src: Path, dst: Path):
    """Language-model weights of a Mistral3ForConditionalGeneration checkpoint as a Ministral3ForCausalLM folder."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    new_map = {}
    for shard in sorted(set(idx.values())):
        tensors = {}
        with safe_open(str(src / shard), "pt") as f:
            for k in f.keys():
                if k.startswith("language_model."):
                    tensors[k[len("language_model."):]] = f.get_tensor(k)
        if tensors:
            save_file(tensors, str(dst / shard), metadata={"format": "pt"})
            new_map.update({k: shard for k in tensors})
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": new_map}))
    cfg = json.loads((src / "config.json").read_text())
    tc = dict(cfg["text_config"])
    tc["architectures"] = ["Ministral3ForCausalLM"]
    tc.setdefault("tie_word_embeddings", cfg.get("tie_word_embeddings", False))
    tc.setdefault("torch_dtype", "bfloat16")
    (dst / "config.json").write_text(json.dumps(tc, indent=1))
    for name in TOK_FILES:
        if (src / name).exists():
            shutil.copy(src / name, dst / name)
    return dst


def score_classifier(path, labels, items):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    sys.path.insert(0, str(ROOT))
    from halo.data.chat_render import render_chat_template, tokenize_rendered
    tok = AutoTokenizer.from_pretrained(str(path))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    m = AutoModelForSequenceClassification.from_pretrained(str(path), dtype=torch.bfloat16, device_map="cuda").eval()
    m.config.pad_token_id = pad
    names = [m.config.id2label[i] for i in range(m.config.num_labels)]
    assert names == labels, f"model labels {names} != eval labels"
    enc = [tokenize_rendered(tok, render_chat_template(tok, it["prompt"]), truncation=True, max_length=512)["input_ids"]
           for it in items]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out = [None] * len(enc)
    with torch.no_grad():
        for s in range(0, len(order), 32):
            idx = order[s:s + 32]
            L = max(len(enc[i]) for i in idx)
            ids = torch.full((len(idx), L), pad, dtype=torch.long)
            att = torch.zeros_like(ids)
            for j, i in enumerate(idx):
                ids[j, :len(enc[i])] = torch.tensor(enc[i])
                att[j, :len(enc[i])] = 1
            lg = m(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float().cpu()
            for j, i in enumerate(idx):
                out[i] = torch.log_softmax(lg[j], -1).tolist()
    return out, {"kind": "classifier", "max_tokens": max(map(len, enc)), "truncated": sum(len(e) >= 512 for e in enc)}


def score_chat(path, labels, items):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16, device_map="cuda").eval()
    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out = []
    for it in items:
        prompt = tok.apply_chat_template(it["messages"], add_generation_prompt=True, tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        conts = []
        for lab in labels:
            full = tok.apply_chat_template(it["messages"] + [{"role": "assistant", "content": lab}], tokenize=False)
            cont = full[len(prompt):] if full.startswith(prompt) else lab + (tok.eos_token or "")
            conts.append(tok(cont, add_special_tokens=False)["input_ids"])
        k = max(len(c) for c in conts)
        ids = torch.full((len(labels), len(p_ids) + k), pad, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, c in enumerate(conts):
            seq = p_ids + c
            ids[i, :len(seq)] = torch.tensor(seq)
            att[i, :len(seq)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
            lp = torch.log_softmax(logits[:, len(p_ids) - 1:len(p_ids) - 1 + k].float(), -1)
        out.append([float(lp[i, torch.arange(len(c), device=dev), torch.tensor(c, device=dev)].sum())
                    for i, c in enumerate(conts)])
    return out, {"kind": "chat (log-prob of each name)"}


def bootstrap_ci(correct, prompt_ids, seed, n=2000):
    """95% range from resampling the 30 test prompts (texts of one prompt move together)."""
    by = {}
    for c, p in zip(correct, prompt_ids):
        by.setdefault(p, []).append(c)
    groups = list(by.values())
    rng = random.Random(seed)
    accs = []
    for _ in range(n):
        pick = [groups[rng.randrange(len(groups))] for _ in groups]
        accs.append(sum(map(sum, pick)) / sum(map(len, pick)))
    accs.sort()
    return [accs[int(0.025 * n)], accs[int(0.975 * n) - 1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="hub id or local folder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    import torch
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    labels, lock, clf, gen = load_eval()
    path = resolve(a.model)
    cfg = json.loads((path / "config.json").read_text())
    arch = (cfg.get("architectures") or [""])[0]
    tmp = None
    if arch.endswith("ForSequenceClassification"):
        scores, info = score_classifier(path, labels, clf)
    else:
        if cfg.get("model_type") == "mistral3":  # vision-language checkpoint: text-only copy first
            # ~16 GB: next to the Hugging Face cache (or TMPDIR), not in a possibly small /tmp
            from huggingface_hub import constants
            tmp = Path(tempfile.mkdtemp(prefix="ntl_textonly_", dir=os.environ.get("TMPDIR") or constants.HF_HOME))
            path = textonly(path, tmp)
        scores, info = score_chat(path, labels, gen)
    pred = [labels[max(range(len(labels)), key=lambda k: s[k])] for s in scores]
    correct = [int(p == r["label"]) for p, r in zip(pred, clf)]
    acc = sum(correct) / len(correct)
    rep = {"model": a.model, "seed": a.seed, "accuracy": acc, "n_texts": len(correct),
           "n_prompts": len(set(r["prompt_id"] for r in clf)), "ci95_prompt_bootstrap": bootstrap_ci(
               correct, [r["prompt_id"] for r in clf], a.seed), "chance": 1 / len(labels),
           "test_lock_sha256": lock["lock_sha256"], "architecture": arch, **info,
           "gpu": torch.cuda.get_device_name(0), "minutes": round((time.time() - t0) / 60, 1),
           "predictions": [{"id": r["id"], "label": r["label"], "pred": p} for r, p in zip(clf, pred)]}
    # default report path is outside the repo checkout (the system temp folder)
    out = a.out or str(Path(tempfile.gettempdir()) / f"eval_{a.model.strip('/').replace('/', '__')}_seed{a.seed}.json")
    Path(out).write_text(json.dumps(rep, indent=1))
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({k: v for k, v in rep.items() if k != "predictions"}))
    print(f"report: {out}")
    print(f"ACCURACY {acc:.4f}")


if __name__ == "__main__":
    main()
