"""Name that LLM classifier pilot (9 Dec 2026), Modal side, Halo's own image and the ntl-halo volume.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run ntl_pilot/scripts/modal_clf.py::textonly
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run ntl_pilot/scripts/modal_clf.py::evaluate --runs ntl-clf-official,ntl-clf-pool

textonly: Halo's classification trainer refuses multimodal checkpoints (Mistral3ForConditionalGeneration has no
sequence-classification head). This writes the language model of Ministral-3-8B-Instruct-2512-BF16 alone as a
Ministral3ForCausalLM checkpoint (keys 'language_model.*' with the prefix removed, config = text_config) to
/mnt/halo/models/ministral3-8b-instruct-text, then checks that it gives the same next-token logits as the original.
transformers loads it as Ministral3ForSequenceClassification for training.

merge (step 1 of the Kaggle recipe, 9 Dec): merges the stage-1 LoRA + score head of a checkpoint into the text-only
base (in fp32, saved bf16) as a Ministral3ForSequenceClassification at MERGED, the base of the stage-2 run; checks the
merged model against base + adapter on all dev texts.

evaluate: dev texts (data/clf_dev.jsonl) through base + LoRA/score head of the last checkpoint of each run, rendered
and tokenized exactly as Halo's classification trainer does (render_chat_template + tokenize_rendered, max_length 512).
Writes runs/rank/<run>_ft.json in the label-ranking format, so scripts/results.py reads it.
"""
import json
import time
from pathlib import Path

import modal

ROOT = "/media/skr/storage/kaggle/halo/ntl_pilot"
REPO = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
OUT = "/mnt/halo/models/ministral3-8b-instruct-text"
MERGED = "/mnt/halo/models/ministral3-8b-clf-stage1"  # step 1 (9 Dec): stage-1 adapter + head merged, stage-2 base
TOK_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
             "generation_config.json", "tekken.json")
app = modal.App("ntl-clf")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false",
          "PYTHONPATH": "/workspace"})
    .add_local_file(f"{ROOT}/data/clf_dev.jsonl", "/work/clf_dev.jsonl")
    .add_local_file(f"{ROOT}/data/split.json", "/work/split.json")
)
volume = modal.Volume.from_name("ntl-halo", create_if_missing=True, version=2)


@app.function(image=image, cpu=8, memory=98304, volumes={"/mnt/halo": volume}, timeout=40 * 60)
def make_textonly() -> dict:
    import shutil

    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText,
                              AutoModelForSequenceClassification, AutoTokenizer)

    t0 = time.time()
    src = Path(snapshot_download(REPO, ignore_patterns=["consolidated*"]))
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    idx = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    new_map = {}
    for shard in sorted(set(idx.values())):
        tensors = {}
        with safe_open(str(src / shard), "pt") as f:
            for k in f.keys():
                if k.startswith("language_model."):
                    tensors[k[len("language_model."):]] = f.get_tensor(k)
        if tensors:
            save_file(tensors, str(out / shard), metadata={"format": "pt"})
            new_map.update({k: shard for k in tensors})
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": new_map}, indent=1))
    cfg = json.loads((src / "config.json").read_text())
    tc = dict(cfg["text_config"])
    tc["architectures"] = ["Ministral3ForCausalLM"]
    tc.setdefault("tie_word_embeddings", cfg.get("tie_word_embeddings", False))
    tc.setdefault("torch_dtype", "bfloat16")
    (out / "config.json").write_text(json.dumps(tc, indent=1))
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
                 "generation_config.json", "tekken.json"):
        if (src / name).exists():
            shutil.copy(src / name, out / name)
    volume.commit()
    res = {"tensors": len(new_map), "write_s": round(time.time() - t0),
           "keys_sample": sorted(new_map)[:3] + [k for k in new_map if "lm_head" in k]}

    # Check: same next-token logits as the original on one short chat text.
    tok = AutoTokenizer.from_pretrained(str(out))
    msgs = [{"role": "system", "content": "Identify which AI model wrote the following text."},
            {"role": "user", "content": "The ward lies hushed beneath fluorescent half-light."}]
    ids = tok.apply_chat_template(msgs, return_tensors="pt", return_dict=True)["input_ids"]
    with torch.no_grad():
        a = AutoModelForCausalLM.from_pretrained(str(out), dtype=torch.bfloat16).eval()
        la = a(input_ids=ids).logits[0, -1].float()
        res["text_class"] = type(a).__name__
        del a
        b = AutoModelForImageTextToText.from_pretrained(str(src), dtype=torch.bfloat16).eval()
        lb = b(input_ids=ids).logits[0, -1].float()
        del b
    res["max_abs_logit_diff"] = float((la - lb).abs().max())
    res["same_argmax"] = bool(la.argmax() == lb.argmax())
    res["seq_cls_class"] = AutoModelForSequenceClassification._model_mapping[type(AutoConfig.from_pretrained(str(out)))].__name__
    res["n_tokens"] = int(ids.shape[1])
    res["total_s"] = round(time.time() - t0)
    return res


@app.local_entrypoint()
def textonly():
    print(json.dumps(make_textonly.remote(), indent=1))


def _last_ckpt(run):
    ck = Path("/mnt/halo/checkpoints") / run
    cks = sorted(ck.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    cks = [c for c in cks if (c / "adapter_config.json").exists()]
    if (ck / "adapter_config.json").exists():
        return ck
    return cks[-1] if cks else None


def _encode(tok, items):
    from halo.data.chat_render import render_chat_template, tokenize_rendered
    return [tokenize_rendered(tok, render_chat_template(tok, it["prompt"]), truncation=True, max_length=512)["input_ids"]
            for it in items]


def _logits(model, enc, pad, bs=32):
    """Right-padded batches sorted by length, as before; returns [n, 18] float logits in the input order."""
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


def _token_check(tok, items, enc, labels) -> dict:
    """Kaggle lesson (nishantdahal: a train/inference end-token mismatch flipped 14% of predictions): our ids must equal
    what Halo's training path (tokenize_classification_row) gives for the same rows."""
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("halo_clf_script", "/workspace/scripts/training/classification.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        l2i = {lab: i for i, lab in enumerate(labels)}
        bad = sum(mod.tokenize_classification_row({"prompt": it["prompt"], "label": it["label"]}, tokenizer=tok,
                                                  max_length=512, label_to_id=l2i, is_multi_label=False)["input_ids"] != e
                  for it, e in zip(items, enc))
    except Exception as exc:  # report, do not fail the eval
        return {"error": repr(exc)[:500]}
    last = sorted({e[-1] for e in enc})
    return {"rows": len(items), "mismatched": int(bad), "last_tokens": tok.convert_ids_to_tokens(last),
            "pad_id": tok.pad_token_id, "eos_id": tok.eos_token_id, "truncated": sum(len(e) >= 512 for e in enc)}


@app.function(image=image, gpu="H100", cpu=8, memory=131072, volumes={"/mnt/halo": volume}, timeout=30 * 60)
def merge_stage1(run: str, ckpt: str) -> dict:
    import shutil

    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t0 = time.time()
    labels = json.load(open("/work/split.json"))["labels"]
    assert labels == sorted(labels)  # Halo's label ids are the sorted label strings
    items = [json.loads(line) for line in open("/work/clf_dev.jsonl")]
    gold = torch.tensor([labels.index(it["label"]) for it in items])
    ad = Path("/mnt/halo/checkpoints") / run / ckpt
    base = json.loads((ad / "adapter_config.json").read_text())["base_model_name_or_path"]
    tok = AutoTokenizer.from_pretrained(str(ad))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc = _encode(tok, items)
    m = AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(labels), dtype=torch.float32,
                                                           device_map="cuda")
    m.config.pad_token_id = pad
    m = PeftModel.from_pretrained(m, str(ad)).eval()
    ref = _logits(m, enc, pad)
    m = m.merge_and_unload()
    m.config.id2label = dict(enumerate(labels))
    m.config.label2id = {lab: i for i, lab in enumerate(labels)}
    m.config.problem_type = "single_label_classification"
    m = m.to(torch.bfloat16)
    out = Path(MERGED)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    m.save_pretrained(str(out), safe_serialization=True, max_shard_size="5GB")
    for name in TOK_FILES:
        if (Path(base) / name).exists():
            shutil.copy(Path(base) / name, out / name)
    (out / "MERGED_FROM.json").write_text(json.dumps({"base": base, "adapter": str(ad)}, indent=1))
    volume.commit()
    del m
    torch.cuda.empty_cache()
    m2 = AutoModelForSequenceClassification.from_pretrained(str(out), dtype=torch.bfloat16, device_map="cuda").eval()
    got = _logits(m2, enc, pad)
    return {"merged": str(out), "from": str(ad), "base": base, "files": sorted(p.name for p in out.iterdir()),
            "saved_num_labels": m2.config.num_labels, "saved_pad_id": m2.config.pad_token_id,
            "dev_acc_adapter_fp32": float((ref.argmax(-1) == gold).float().mean()),
            "dev_acc_merged_bf16": float((got.argmax(-1) == gold).float().mean()),
            "argmax_agree": float((ref.argmax(-1) == got.argmax(-1)).float().mean()),
            "max_abs_logit_diff": float((ref - got).abs().max()), "total_s": round(time.time() - t0)}


@app.local_entrypoint()
def merge(run: str = "ntl-clf-pool2", ckpt: str = "checkpoint-3841"):
    print(json.dumps(merge_stage1.remote(run, ckpt), indent=1))


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={"/mnt/halo": volume}, timeout=30 * 60)
def score(run: str) -> dict:
    import torch
    from halo.data.chat_render import render_chat_template
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t0 = time.time()
    labels = json.load(open("/work/split.json"))["labels"]
    items = [json.loads(line) for line in open("/work/clf_dev.jsonl")]
    ad = _last_ckpt(run)
    if ad is None:
        return {"run": run, "error": "no adapter checkpoint"}
    saved_cfg = None
    for c in (ad / "config.json", ad.parent / "config.json"):
        if c.exists():
            saved_cfg = json.loads(c.read_text())
            break
    if saved_cfg and saved_cfg.get("id2label"):
        id2label = [saved_cfg["id2label"][str(i)] for i in range(len(labels))]
        assert id2label == labels, (id2label, labels)
    tok = AutoTokenizer.from_pretrained(str(ad) if (ad / "tokenizer_config.json").exists() else OUT)
    base = json.loads((ad / "adapter_config.json").read_text()).get("base_model_name_or_path") or OUT
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=len(labels), dtype=torch.bfloat16,
                                                               device_map="cuda")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model.config.pad_token_id = pad
    model = PeftModel.from_pretrained(model, str(ad)).eval()
    enc = _encode(tok, items)
    logits = _logits(model, enc, pad).tolist()
    rows = [{"id": it["id"], "prompt_id": it["prompt_id"], "label": it["label"],
             "scores": torch.log_softmax(torch.tensor(lg), -1).tolist()} for it, lg in zip(items, logits)]
    acc = sum(labels[max(range(len(labels)), key=lambda k: r["scores"][k])] == r["label"] for r in rows) / len(rows)
    example = render_chat_template(tok, items[0]["prompt"])
    return {"run": run, "adapter": str(ad), "base": base, "labels": labels, "rows": rows, "acc": acc,
            "token_check": _token_check(tok, items, enc, labels),
            "label_order_checked": bool(saved_cfg and saved_cfg.get("id2label")),
            "example_tail": example[-120:], "n_tokens_max": max(len(e) for e in enc), "total_s": round(time.time() - t0)}


@app.local_entrypoint()
def evaluate(runs: str = "ntl-clf-official"):
    d = Path(ROOT) / "runs" / "rank"
    d.mkdir(parents=True, exist_ok=True)
    keys = runs.split(",")
    for k, res in zip(keys, score.map(keys, return_exceptions=True)):
        if isinstance(res, Exception) or "error" in res:
            print(k, "FAILED:", repr(res)[:1500])
            continue
        key = k.replace("ntl-clf-", "clf_ministral3_8b_").replace("-", "_")
        meta = {x: res[x] for x in ("run", "adapter", "base", "labels", "label_order_checked", "example_tail",
                                    "token_check")}
        (d / f"{key}_ft.json").write_text(json.dumps({**meta, "key": key, "rows": res["rows"]}))
        print(f"{k}: dev accuracy {res['acc']:.3f}; adapter {res['adapter']}; labels checked "
              f"{res['label_order_checked']}; max tokens {res['n_tokens_max']}; {res['total_s']} s; "
              f"tail {res['example_tail'][-60:]!r}\n  base {res['base']}; token check {res['token_check']}")
