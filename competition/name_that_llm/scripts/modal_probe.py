"""Name that LLM: linear probe of untrained models. Each model reads all 2,699 train.csv texts once (raw text, no chat
template); we mean-pool hidden states at 4 depths and fit logistic regression on the 120 train prompts, scored on the
30 dev prompts (same split as the pilot, data/split.json). One Modal GPU per model, all in parallel, Halo's image.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run ntl_pilot/scripts/modal_probe.py [--models qwen3_4b,ministral3_8b,gemma4_e4b,gemma4_26b]

Writes runs/probe/<model>.json (scores) and keeps the pooled features in the ntl-halo volume (/probe/<model>.npz).
"""
import io
import json
import time
from pathlib import Path

import modal

ROOT = "/media/skr/storage/kaggle/halo/ntl_pilot"
app = modal.App("ntl-probe")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(f"{ROOT}/data/train.csv", "/work/train.csv")
    .add_local_file(f"{ROOT}/data/split.json", "/work/split.json")
)
volume = modal.Volume.from_name("ntl-halo", create_if_missing=True, version=2)

# key: (hf repo, gpu, snapshot ignore patterns)
MODELS = {
    "qwen3_4b": ("Qwen/Qwen3-4B-Instruct-2507", "L40S", []),
    "ministral3_8b": ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "L40S", ["consolidated*"]),
    "gemma4_e4b": ("google/gemma-4-E4B-it", "L40S", []),
    "gemma4_26b": ("google/gemma-4-26B-A4B-it", "H100", []),
}
FRACS = (0.25, 0.5, 0.75, 1.0)


def _load(path):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(path)
    except Exception:  # noqa: BLE001
        from transformers import AutoProcessor
        tok = AutoProcessor.from_pretrained(path).tokenizer
    cfg = AutoConfig.from_pretrained(path)
    cls = AutoModelForImageTextToText if "ConditionalGeneration" in (cfg.architectures or [""])[0] else AutoModelForCausalLM
    model = cls.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok, model


def _fit(X, y, tr, dv):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler

    company = np.array([s.split("-")[0].rstrip("0123456789.") for s in y])
    sc = StandardScaler().fit(X[tr])
    out = {}
    for C in (0.01, 0.1, 1.0):
        clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
        p = clf.predict(sc.transform(X[dv]))
        pc = np.array([s.split("-")[0].rstrip("0123456789.") for s in p])
        out[f"C={C}"] = {"acc": round(float((p == y[dv]).mean()), 3),
                         "macro_f1": round(float(f1_score(y[dv], p, average="macro")), 3),
                         "company_acc": round(float((pc == company[dv]).mean()), 3)}
    return out


@app.function(image=image, cpu=8, memory=65536, volumes={"/mnt/halo": volume},
              timeout=25 * 60)  # hard cap per model: L40S ~$0.8, H100 ~$1.7
def probe(key: str) -> dict:
    import csv
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download

    repo, _, ignore = MODELS[key]
    t0 = time.time()
    res = {"key": key, "model": repo}
    path = snapshot_download(repo, ignore_patterns=ignore or None)
    volume.commit()
    res["download_s"] = round(time.time() - t0)
    tok, model = _load(path)
    res["load_s"] = round(time.time() - t0)

    csv.field_size_limit(10**7)
    rows = list(csv.DictReader(open("/work/train.csv", newline="", encoding="utf-8")))
    split = json.load(open("/work/split.json"))
    texts = [r["text"] for r in rows]
    y = np.array([r["model"] for r in rows])
    dv = np.array([r["prompt_id"] in set(split["dev_prompts"]) for r in rows])
    tr = ~dv

    pooled = None
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
            enc.pop("token_type_ids", None)
            hs = model(**enc, output_hidden_states=True).hidden_states
            if pooled is None:
                n = len(hs) - 1
                layers = sorted({max(1, round(f * n)) for f in FRACS})
                pooled = {l: [] for l in layers}
                res["n_layers"], res["layers"] = n, layers
            m = enc["attention_mask"].unsqueeze(-1).float()
            for l in pooled:
                v = (hs[l].float() * m).sum(1) / m.sum(1)
                pooled[l].append(v.cpu().numpy().astype(np.float32))
    res["embed_s"] = round(time.time() - t0)
    feats = {f"layer{l}": np.concatenate(v) for l, v in pooled.items()}
    buf = io.BytesIO()
    np.savez_compressed(buf, **feats)
    Path("/mnt/halo/probe").mkdir(parents=True, exist_ok=True)
    Path(f"/mnt/halo/probe/{key}.npz").write_bytes(buf.getvalue())
    volume.commit()
    res["scores"] = {name: _fit(X, y, tr, dv) for name, X in feats.items()}
    allX = np.concatenate([feats[k] for k in feats], axis=1)
    res["scores"]["all_layers"] = _fit(allX, y, tr, dv)
    res["total_s"] = round(time.time() - t0)
    return res


@app.local_entrypoint()
def main(models: str = "qwen3_4b,ministral3_8b,gemma4_e4b,gemma4_26b"):
    keys = models.split(",")
    calls = [probe.with_options(gpu=MODELS[k][1]).spawn(k) for k in keys]
    d = Path(ROOT) / "runs" / "probe"
    d.mkdir(parents=True, exist_ok=True)
    for k, c in zip(keys, calls):
        try:
            res = c.get()
        except Exception as e:  # noqa: BLE001
            print(k, "EXCEPTION:", repr(e)[:1500])
            continue
        (d / f"{k}.json").write_text(json.dumps(res, indent=1))
        best = max(((n, C, s) for n, v in res["scores"].items() for C, s in v.items()), key=lambda t: t[2]["acc"])
        print(f"{k}: {res['n_layers']} layers, times dl/load/embed/total {res['download_s']}/{res['load_s']}/"
              f"{res['embed_s']}/{res['total_s']} s; best {best[0]} {best[1]}: {best[2]}")
