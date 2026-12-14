"""HF Jobs: Halo LoRA SFT of Gemma 4 E4B on teacher drone-mission episodes (10 Dec 2026; Halo credits only).

Runs in Halo's image (public.ecr.aws/whitecircle/halo:blackwell-1.3.1) on one RTX PRO 6000. Config from JOB_CFG:
  {"name": "sft_b1", "runs": ["batch1"], "exclude_sessions": [], "max_length": 32768, "epochs": 2,
   "lr": 1e-4, "lora_r": 16, "lora_alpha": 32, "seed": 0, "max_rows": 0}
Steps (each recorded in results.json, uploaded even if a step fails):
  1. env      GPU and library versions
  2. data     download runs/<run>/teacher/* from the private dataset repo, build_sft.py (passing episodes only,
              shortest run per task), render each row with Gemma's chat template and drop rows over max_length
              (a cut episode would lose its ending); length stats per tier
  3. train    `halo launch sft` with the generated config; loss and eval loss with wall-clock times (for charts)
  4. upload   adapter, config, train.jsonl stats, train.log, results.json -> private model repo, folder <name>/
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

W = Path("/work")
DATA_REPO = "sangramrout/uav-gemma-data"
MODEL_REPO = "sangramrout/gemma4-e4b-uav"
BASE = "google/gemma-4-E4B-it"
CFG = json.loads(os.environ["JOB_CFG"])
NAME = CFG["name"]
T0 = time.time()
RES = {"cfg": CFG, "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}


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
            except Exception:  # noqa: BLE001
                RES[name] = {"ok": False, "s": round(time.time() - t), "error": traceback.format_exc()[-3000:]}
            log(name, json.dumps(RES[name])[:2500])
            save()
            return RES[name]["ok"]
        return run
    return deco


@step("env")
def env():
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    import peft
    import torch
    import transformers
    return {"gpu": smi, "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


@step("data")
def data():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    pats = [f"runs/{r}/teacher/*/{f}" for r in CFG["runs"] for f in ("traj.jsonl", "results.jsonl")]
    d = Path(snapshot_download(DATA_REPO, repo_type="dataset", allow_patterns=pats + ["code/build_sft.py"],
                               local_dir=str(W / "src")))
    raw = W / "data" / "raw.jsonl"
    out = subprocess.run([sys.executable, str(d / "code/build_sft.py"), "--runs",
                          *[str(d / "runs" / r) for r in CFG["runs"]], "--out", str(raw), "--max_chars", "2000000",
                          "--exclude_sessions", ",".join(CFG.get("exclude_sessions", [])),
                          *CFG.get("build_args", [])],
                         capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stdout[-2000:] + out.stderr[-2000:])
    snapshot_download(BASE)
    tok = AutoTokenizer.from_pretrained(BASE)
    rows, lens, dropped = [], [], 0
    for line in open(raw):
        r = json.loads(line)
        text = tok.apply_chat_template(r["prompt"], tools=r["tools"], tokenize=False)
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        r["meta"]["tokens"] = n
        lens.append(n)
        if n > CFG.get("max_length", 65536):
            dropped += 1
        rows.append(r)
    ALL.extend(rows)
    rows = [r for r in rows if r["meta"]["tokens"] <= CFG.get("max_length", 65536)]
    from collections import Counter
    return {"build_sft": out.stdout.strip()[-1500:], "rows_built": len(lens), "rows_kept": len(rows),
            "dropped_over_max_length": dropped,
            "tokens": {"p50": pct(lens, .5), "p90": pct(lens, .9), "p99": pct(lens, .99), "max": max(lens or [0]),
                       "kept_total": sum(r["meta"]["tokens"] for r in rows)},
            "by_tier": dict(Counter(r["meta"]["tier"] for r in rows)),
            "by_difficulty": dict(Counter(r["meta"]["difficulty"] for r in rows)),
            "by_teacher": dict(Counter(r["meta"]["teacher"] for r in rows))}


ALL = []


def write_train(maxlen):
    """Rows that fit maxlen (a cut episode would lose its ending); max_rows subsamples with the seed."""
    rows = [r for r in ALL if r["meta"]["tokens"] <= maxlen]
    if CFG.get("max_rows"):
        import random
        random.Random(CFG.get("seed", 0)).shuffle(rows)
        rows = rows[: CFG["max_rows"]]
    with open(W / "data" / "train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"prompt": r["prompt"], "tools": r["tools"]}) + "\n")
    with open(W / "data" / "train_meta.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r["meta"]) + "\n")
    return len(rows)


def write_cfg(maxlen):
    c = {
        "model_name_or_path": BASE, "dataset": str(W / "data/train.jsonl"), "conversation_field": "prompt",
        "tools_field": "tools", "test_size": CFG.get("test_size", 0.05),
        "assistant_message_template": "<|turn>model\n", "pad_token": "<pad>", "attn_implementation": "sdpa",
        "packing": False, "max_length": maxlen,
        "use_peft": True, "lora_r": CFG.get("lora_r", 16), "lora_alpha": CFG.get("lora_alpha", 32),
        "lora_dropout": CFG.get("lora_dropout", 0.05),
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": CFG.get("grad_accum", 8), "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "num_train_epochs": CFG.get("epochs", 2), "learning_rate": CFG.get("lr", 1e-4),
        "lr_scheduler_type": "cosine", "warmup_steps": CFG.get("warmup_steps", 2), "seed": CFG.get("seed", 0),
        "output_dir": str(W / "checkpoints" / NAME), "eval_strategy": "steps", "eval_steps": CFG.get("eval_steps", 10),
        "save_strategy": "epoch", "save_total_limit": 3, "save_only_model": True,
        "logging_steps": 1, "logging_first_step": True, "report_to": "none", "remove_unused_columns": False,
        "dataloader_num_workers": 0,
    }
    c.update(CFG.get("extra", {}))  # e.g. {"use_liger_kernel": true} to avoid full-vocab logits at 64K tokens
    import yaml
    p = W / "data" / f"sft-{NAME}.yaml"
    p.write_text(yaml.safe_dump(c, sort_keys=False))
    return p


@step("train")
def train():
    """Try max_length, then the fallbacks: Gemma 4's multimodal wrapper keeps the full-vocab logits (Halo forces the
    fused loss off there), so 64K-token rows may not fit one 96 GB GPU."""
    tried = []
    for ml in [CFG.get("max_length", 65536), *CFG.get("max_length_fallbacks", [49152, 32768])]:
        n = write_train(ml)
        out = train_once(ml)
        tried.append({"max_length": ml, "rows": n, "ok": out.get("ok", False), "oom": out.get("oom", False)})
        if out.get("ok") or not out.get("oom"):
            out["tried"] = tried
            if not out.get("ok"):
                raise RuntimeError(json.dumps(out)[-3000:])
            return out
        log("OOM at max_length", ml, "-> next fallback")
    raise RuntimeError(f"OOM at every max_length: {tried}")


def train_once(maxlen):
    cfg = write_cfg(maxlen)
    shutil.rmtree(W / "checkpoints" / NAME, ignore_errors=True)
    logf = W / f"train_{maxlen}.log"
    t = time.time()
    curve = []  # (seconds since train start, kind, value) for the loss-vs-time charts
    with open(logf, "w") as fh:
        p = subprocess.Popen(["halo", "launch", "sft", str(cfg)], cwd="/workspace", stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        for line in p.stdout:
            fh.write(line)
            fh.flush()
            for kind in ("loss", "eval_loss"):
                m = re.search(rf"'{kind}': '?([0-9.]+)", line)
                if m:
                    curve.append([round(time.time() - t, 1), kind, float(m.group(1))])
                    if kind == "eval_loss" or len(curve) % 10 == 0:
                        log(kind, m.group(1))
        rc = p.wait()
    (W / "curve.json").write_text(json.dumps(curve))
    shutil.copy(logf, W / "train.log")
    if rc != 0:
        tail = logf.read_text(errors="replace")[-3000:]
        return {"ok": False, "oom": "OutOfMemory" in tail or "out of memory" in tail, "rc": rc, "tail": tail}
    tl = [v for _, k, v in curve if k == "loss"]
    ev = [v for _, k, v in curve if k == "eval_loss"]
    return {"ok": True, "max_length": maxlen, "train_s": round(time.time() - t), "loss_first5": tl[:5],
            "loss_last5": tl[-5:], "eval_losses": ev, "steps_logged": len(tl)}


def adapter_dir():
    out = W / "checkpoints" / NAME
    if (out / "adapter_config.json").exists():
        return out
    cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return cks[-1] if cks else None


@step("upload")
def upload():
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(MODEL_REPO, private=True, exist_ok=True)
    for f in ("results.json", "train.log", "curve.json", "data/train_meta.jsonl",
              *[str(p.relative_to(W)) for p in (W / "data").glob("sft-*.yaml")]):
        if (W / f).exists():
            api.upload_file(path_or_fileobj=str(W / f), path_in_repo=f"{NAME}/{Path(f).name}", repo_id=MODEL_REPO)
    a = adapter_dir()
    if a is None:
        return {"adapter": "none"}
    api.upload_folder(folder_path=str(a), path_in_repo=f"{NAME}/adapter", repo_id=MODEL_REPO,
                      ignore_patterns=["optimizer*", "*.pt", "rng_state*", "scheduler*", "trainer_state*"])
    # per-epoch checkpoints too (cheap: LoRA only), for the epoch comparison
    for ck in sorted((W / "checkpoints" / NAME).glob("checkpoint-*")):
        api.upload_folder(folder_path=str(ck), path_in_repo=f"{NAME}/{ck.name}", repo_id=MODEL_REPO,
                          ignore_patterns=["optimizer*", "*.pt", "rng_state*", "scheduler*"])
    return {"adapter": str(a), "repo": f"{MODEL_REPO}/{NAME}"}


if __name__ == "__main__":
    (W / "data").mkdir(parents=True, exist_ok=True)
    env()
    if data():
        train()
    RES["total_min"] = round((time.time() - T0) / 60, 1)
    save()
    upload()
    log("DONE", json.dumps({k: (v.get("ok") if isinstance(v, dict) else v) for k, v in RES.items() if k != "cfg"}))
