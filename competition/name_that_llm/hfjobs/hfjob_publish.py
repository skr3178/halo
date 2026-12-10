"""Entry 3 follow-up job (10 Dec 2026), after the FINAL run: build the one checkpoint we hand in, and check the judges'
eval command on it and on the base model. HF Jobs, Halo image blackwell-1.3.0, 1x RTX PRO 6000.

  1. text-only copy of the base; merge final/stage1 adapter (fp32) -> bf16; merge final/stage2 adapter on top (fp32)
     -> bf16 = FINAL: one Ministral3ForSequenceClassification folder with id2label = the 18 authors and the tokenizer
     the final scoring used (the stage-2 checkpoint's)
  2. upload FINAL to the root of the repo (public from the 10 Dec rerun) sangramrout/ministral3-8b-name-that-llm (no README; card written later)
  3. judges' check from a mock clean checkout (competition/name_that_llm from the job repo + Halo's own halo package):
       eval_command.py --model <FINAL folder>                     --seed 0
       eval_command.py --model sangramrout/ministral3-8b-name-that-llm --seed 1   (from the hub)
       eval_command.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 0   (no token, as in the rerun)
     and compare with the FINAL run's results.json (stage 2 test acc, untrained 0.0556)
  4. upload the reports to final/eval_check/
"""
import json
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path

W = Path("/work")
BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
OUT_REPO = "sangramrout/ministral3-8b-name-that-llm"
JOB_REPO = "sangramrout/ntl-hfjobs-test"
TEXT = W / "models/text"
M1 = W / "models/merged-stage1"
FINAL = W / "models/final"
CO = W / "checkout"
TOK_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
             "generation_config.json", "tekken.json")
T0 = time.time()
RES = {"started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def save():
    (W / "publish_results.json").write_text(json.dumps(RES, indent=1))


def step(name):
    def deco(fn):
        def run(*a, **k):
            t = time.time()
            log("==", name)
            try:
                RES[name] = {"ok": True, "s": round(time.time() - t), **(fn(*a, **k) or {})}
                RES[name]["s"] = round(time.time() - t)
            except Exception:
                RES[name] = {"ok": False, "s": round(time.time() - t), "error": traceback.format_exc()[-3000:]}
            log(name, json.dumps(RES[name])[:1500])
            save()
            return RES[name]["ok"]
        return run
    return deco


def api():
    from huggingface_hub import HfApi
    a = HfApi()
    # 10 Dec 23:45 IST rerun: the user made the repo public (private storage limit blocked the first upload)
    return a


@step("download")
def download():
    from huggingface_hub import snapshot_download
    src = snapshot_download(BASE, ignore_patterns=["consolidated*"])
    ad = snapshot_download(OUT_REPO, allow_patterns=["final/stage1/*", "final/stage2/*", "final/results/results.json"])
    snapshot_download(JOB_REPO, allow_patterns=["job_eval/*"], local_dir=str(W / "src"))
    RES["_src"], RES["_ad"] = src, ad
    ref = json.loads((Path(ad) / "final/results/results.json").read_text())
    RES["_ref"] = {"untrained": ref["baseline_untrained"]["test_acc"], "stage1": ref["score_stage1"]["test_acc"],
                   "stage2": ref["score_stage2"]["test_acc"]}
    return {"reference": RES["_ref"]}


@step("textonly")
def textonly():
    import sys
    sys.path.insert(0, str(W / "src/job_eval/name_that_llm/scripts"))
    from eval_command import textonly as to
    TEXT.mkdir(parents=True, exist_ok=True)
    to(Path(RES["_src"]), TEXT)
    return {}


def _merge(base, adapter, dst, labels, tok_from):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tok_from))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    m = AutoModelForSequenceClassification.from_pretrained(str(base), num_labels=len(labels), dtype=torch.float32,
                                                           device_map="cuda")
    m.config.pad_token_id = pad
    m = PeftModel.from_pretrained(m, str(adapter)).merge_and_unload()
    m.config.id2label = dict(enumerate(labels))
    m.config.label2id = {lab: i for i, lab in enumerate(labels)}
    m.config.problem_type = "single_label_classification"
    m = m.to(torch.bfloat16)
    dst.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(str(dst), safe_serialization=True, max_shard_size="5GB")
    for name in TOK_FILES:
        if (Path(tok_from) / name).exists():
            shutil.copy(Path(tok_from) / name, dst / name)
    del m
    torch.cuda.empty_cache()
    return pad


@step("merge")
def merge():
    labels = json.load(open(W / "src/job_eval/name_that_llm/eval_data/labels.json"))
    ad = Path(RES["_ad"]) / "final"
    p1 = _merge(TEXT, ad / "stage1", M1, labels, ad / "stage1")
    p2 = _merge(M1, ad / "stage2", FINAL, labels, ad / "stage2")
    (FINAL / "MERGED_FROM.json").write_text(json.dumps({
        "base": BASE + " (language-model weights only)", "stage1_adapter": OUT_REPO + "/final/stage1",
        "stage2_adapter": OUT_REPO + "/final/stage2", "dtype": "merged in fp32, saved in bf16"}, indent=1))
    shutil.rmtree(M1, ignore_errors=True)
    return {"pad_stage1": p1, "pad_stage2": p2, "files": sorted(p.name for p in FINAL.iterdir())}


@step("upload_final")
def upload_final():
    api().upload_folder(folder_path=str(FINAL), repo_id=OUT_REPO, commit_message="final merged classifier (stage 1 + 2)",
                        ignore_patterns=["README.md"])
    return {"repo": OUT_REPO}


def _checkout():
    if CO.exists():
        return
    (CO / "competition").mkdir(parents=True)
    shutil.copytree(W / "src/job_eval/name_that_llm", CO / "competition/name_that_llm")
    os.symlink("/workspace/halo", CO / "halo")  # the halo package of the image = Halo's base commit code


def _eval(tag, model, seed, token=True):
    _checkout()
    env = {k: v for k, v in os.environ.items() if token or k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env.pop("PYTHONPATH", None)
    if not token:
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        env["HF_HOME"] = str(W / "hf_notoken")  # fresh cache, no saved token, base downloaded again
    out = W / "eval_check" / f"{tag}.json"
    out.parent.mkdir(exist_ok=True)
    cmd = ["python3", "competition/name_that_llm/scripts/eval_command.py", "--model", model, "--seed", str(seed),
           "--out", str(out)]
    t = time.time()
    p = subprocess.run(cmd, cwd=CO, env=env, capture_output=True, text=True)
    (W / "eval_check" / f"{tag}.log").write_text(p.stdout + "\n" + p.stderr)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-2500:])
    r = json.loads(out.read_text())
    return {"accuracy": r["accuracy"], "ci95": r["ci95_prompt_bootstrap"], "minutes_wall": round((time.time() - t) / 60, 1),
            "cmd": " ".join(cmd[1:5]) + f" --seed {seed}"}


@step("eval_final_local")
def eval_final_local():
    r = _eval("final_local_seed0", str(FINAL), 0)
    r["matches_run"] = abs(r["accuracy"] - RES["_ref"]["stage2"]) < 1e-9
    r["diff_texts"] = round((r["accuracy"] - RES["_ref"]["stage2"]) * 540)
    return r


@step("eval_final_hub")
def eval_final_hub():
    return _eval("final_hub_seed1", OUT_REPO, 1)


@step("eval_base_notoken")
def eval_base_notoken():
    r = _eval("base_notoken_seed0", BASE, 0, token=False)
    r["matches_run"] = abs(r["accuracy"] - RES["_ref"]["untrained"]) < 1e-9
    return r


@step("upload_reports")
def upload_reports():
    RES["total_min"] = round((time.time() - T0) / 60, 1)
    save()
    shutil.copy(W / "publish_results.json", W / "eval_check/publish_results.json")
    api().upload_folder(folder_path=str(W / "eval_check"), path_in_repo="final/eval_check", repo_id=OUT_REPO,
                        commit_message="eval command check")
    return {}


if __name__ == "__main__":
    for d in ("hf", "tmp", "models"):
        (W / d).mkdir(parents=True, exist_ok=True)
    if download() and textonly() and merge():
        eval_final_local()
        if upload_final():
            eval_final_hub()
        eval_base_notoken()
    upload_reports()
    print("RESULTS", json.dumps({k: v for k, v in RES.items() if not k.startswith("_")}, indent=1)[:8000], flush=True)
