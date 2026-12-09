"""Name that LLM: label-ranking eval for the Brev run (same scoring as modal_rank.py, run inside Halo's image on a
plain GPU VM). For each of the 540 dev texts, each of the 18 labels is scored as the assistant reply by its summed
log-prob; highest wins. Scores the raw model (unless --skip_raw), then the model with the LoRA adapter from
/mnt/halo/checkpoints/<run>/ (last checkpoint).

    python3 /mnt/halo/scripts/brev_rank.py --key ministral3_14b [--skip_raw]

Writes /mnt/halo/rank/<key>_<raw|ft>.json, the same format as modal_rank.py (scripts/results.py reads it).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/mnt/halo/scripts")
from modal_rank_core import _adapter_dir, _score_all  # noqa: E402

TEMPLATE = "/mnt/halo/configs/ministral3-instruct-chat.jinja"
# key: (hf repo, adapter run dir under /mnt/halo/checkpoints)
MODELS = {
    "ministral3_8b_5ep": ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "ntl-sft-ministral8b-5ep"),
    "ministral3_14b": ("mistralai/Ministral-3-14B-Instruct-2512-BF16", "ntl-sft-ministral14b"),
    "ministral3_8b_base": ("mistralai/Ministral-3-8B-Base-2512", "ntl-sft-ministral8b-base"),
}


def main():
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, choices=sorted(MODELS))
    ap.add_argument("--skip_raw", action="store_true")
    a = ap.parse_args()
    repo, run = MODELS[a.key]
    t0 = time.time()
    path = snapshot_download(repo, ignore_patterns=["consolidated*"])
    labels = json.load(open("/mnt/halo/data/split.json"))["labels"]
    items = [json.loads(line) for line in open("/mnt/halo/data/dev.jsonl")]
    ad = _adapter_dir(run)
    tok_src = str(ad) if ad is not None and (ad / "tokenizer_config.json").exists() else path
    tok = AutoTokenizer.from_pretrained(tok_src)
    if not getattr(tok, "chat_template", None):  # the Base repo ships no chat template: use the Instruct one
        tok.chat_template = Path(TEMPLATE).read_text()
        tok_src += " + " + TEMPLATE
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(path)
    cls = AutoModelForImageTextToText if "ConditionalGeneration" in (cfg.architectures or [""])[0] else AutoModelForCausalLM
    model = cls.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    meta = {"key": a.key, "model": repo, "adapter": str(ad), "tokenizer": tok_src, "labels": labels}
    ex = items[0]["messages"] + [{"role": "assistant", "content": labels[0]}]
    meta["example_reply_text"] = tok.apply_chat_template(ex, tokenize=False)[-200:]
    out = Path("/mnt/halo/rank")
    out.mkdir(parents=True, exist_ok=True)
    if not a.skip_raw:
        rows = _score_all(model, tok, items, labels)
        (out / f"{a.key}_raw.json").write_text(json.dumps({**meta, "rows": rows}))
        print(f"{a.key} raw done after {time.time() - t0:.0f} s", flush=True)
    if ad is None:
        print(f"{a.key}: no adapter found under /mnt/halo/checkpoints/{run}", flush=True)
        return
    model = PeftModel.from_pretrained(model, str(ad)).eval()
    rows = _score_all(model, tok, items, labels)
    (out / f"{a.key}_ft.json").write_text(json.dumps({**meta, "rows": rows}))
    print(f"{a.key}: adapter {ad}; total {time.time() - t0:.0f} s; reply ends {meta['example_reply_text'][-80:]!r}",
          flush=True)


if __name__ == "__main__":
    main()
