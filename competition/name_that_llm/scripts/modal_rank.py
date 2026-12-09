"""Name that LLM: score a model by ranking all 18 labels by log-probability (no free generation, so no collapse onto a
few favourite answers). For each of the 540 dev texts, the chat prompt is followed by each label as the assistant
reply; the score is the summed log-prob of the reply tokens (label + end of turn). Runs the raw model, then the same
model with the LoRA adapter from /mnt/halo/checkpoints/<run>/ (last checkpoint). One Modal H100 per model.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run ntl_pilot/scripts/modal_rank.py [--models qwen3_4b,ministral3_8b,gemma4_e4b]

Writes runs/rank/<model>_<raw|ft>.json (per-text label scores); scripts/results.py builds the table.
"""
import json
import time
from pathlib import Path

import modal

ROOT = "/media/skr/storage/kaggle/halo/ntl_pilot"
app = modal.App("ntl-rank")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(f"{ROOT}/data/dev.jsonl", "/work/dev.jsonl")
    .add_local_file(f"{ROOT}/data/split.json", "/work/split.json")
)
volume = modal.Volume.from_name("ntl-halo", create_if_missing=True, version=2)

# key: (hf repo, adapter run dir under /mnt/halo/checkpoints, snapshot ignore patterns)
MODELS = {
    "qwen3_4b": ("Qwen/Qwen3-4B-Instruct-2507", "ntl-sft-q1", []),
    "ministral3_8b": ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "ntl-sft-ministral8b", ["consolidated*"]),
    "gemma4_e4b": ("google/gemma-4-E4B-it", "ntl-sft-gemma4e4b", []),
}


def _adapter_dir(run):
    ck = Path("/mnt/halo/checkpoints") / run
    if (ck / "adapter_config.json").exists():
        return ck
    cks = sorted(ck.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    cks = [c for c in cks if (c / "adapter_config.json").exists()]
    return cks[-1] if cks else None


def _score_all(model, tok, items, labels):
    import torch

    out = []
    dev = next(model.parameters()).device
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
        scores = []
        for i, c in enumerate(conts):
            t = torch.tensor(c, device=dev)
            scores.append(float(lp[i, torch.arange(len(c), device=dev), t].sum()))
        out.append({"id": it["id"], "prompt_id": it["prompt_id"], "label": it["label"], "scores": scores})
    return out


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={"/mnt/halo": volume},
              timeout=40 * 60)  # hard cap per model ~$2.7
def rank(key: str) -> dict:
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    repo, run, ignore = MODELS[key]
    t0 = time.time()
    path = snapshot_download(repo, ignore_patterns=ignore or None)
    labels = json.load(open("/work/split.json"))["labels"]
    items = [json.loads(line) for line in open("/work/dev.jsonl")]
    ad = _adapter_dir(run)
    tok_src = str(ad) if ad is not None and (ad / "tokenizer_config.json").exists() else path
    tok = AutoTokenizer.from_pretrained(tok_src)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(path)
    cls = AutoModelForImageTextToText if "ConditionalGeneration" in (cfg.architectures or [""])[0] else AutoModelForCausalLM
    model = cls.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    res = {"key": key, "model": repo, "adapter": str(ad), "tokenizer": tok_src, "labels": labels}
    ex = items[0]["messages"] + [{"role": "assistant", "content": labels[0]}]
    res["example_reply_text"] = tok.apply_chat_template(ex, tokenize=False)[-200:]
    res["raw"] = _score_all(model, tok, items, labels)
    res["raw_s"] = round(time.time() - t0)
    if ad is not None:
        model = PeftModel.from_pretrained(model, str(ad)).eval()
        res["ft"] = _score_all(model, tok, items, labels)
    res["total_s"] = round(time.time() - t0)
    return res


@app.local_entrypoint()
def main(models: str = "qwen3_4b,ministral3_8b,gemma4_e4b"):
    keys = models.split(",")
    calls = [rank.spawn(k) for k in keys]
    d = Path(ROOT) / "runs" / "rank"
    d.mkdir(parents=True, exist_ok=True)
    for k, c in zip(keys, calls):
        try:
            res = c.get()
        except Exception as e:  # noqa: BLE001
            print(k, "EXCEPTION:", repr(e)[:1500])
            continue
        for part in ("raw", "ft"):
            if part in res:
                meta = {x: res[x] for x in ("key", "model", "adapter", "tokenizer", "labels", "example_reply_text")}
                (d / f"{k}_{part}.json").write_text(json.dumps({**meta, "rows": res[part]}))
        print(f"{k}: adapter {res['adapter']}; raw {res['raw_s']} s, total {res['total_s']} s; "
              f"reply text ends: {res['example_reply_text'][-80:]!r}")
