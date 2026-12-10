"""Upload the shipped Matbench model (gpt-oss-20b, fold 0) from the buildops-halo Modal volume to a PRIVATE Hugging Face
repo, with the files staged in hf_staging_mb/ (card, harmony default template, task template, helpers, config).

    HF_TOKEN=... modal run scripts/modal_hf_upload_mb.py --repo sangramrout/gpt-oss-20b-Matbench-kNN

The token goes to the container as an ephemeral Modal secret (not stored in Modal, never printed). The repo is created
private and the job stops unless the Hub reports it private. Training-only files are left out.
9 Dec 2026: uploaded, then switched to public on the user's word (storage). A rerun now stops at the private check;
remove that check (with the user's OK) before updating the public repo.
"""
import os
from pathlib import Path

import modal

SRC = "/mnt/halo/checkpoints/matbench-gptoss-sft-v1-nohint/checkpoint-644"
STAGE = Path(__file__).resolve().parents[1] / "hf_staging_mb"
SKIP = ["README.md", "chat_template.jinja", "scheduler.pt", "trainer_state.json", "moe_expert_token_counts.json",
        "resume_adapter.json", "resume_adapter/*", "resume_adapter/**"]

app = modal.App("matbench-hf-upload")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.0", "hf_xet")
volume = modal.Volume.from_name("buildops-halo", version=2)


@app.function(image=image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, timeout=2 * 3600,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def upload(repo: str, staged: dict) -> str:
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    who = api.whoami()["name"]
    if not repo.startswith(who + "/"):
        raise SystemExit(f"token belongs to {who}, not the owner of {repo}")
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repo).private:
        raise SystemExit(f"{repo} is not private; stopping before any upload")
    api.upload_folder(repo_id=repo, folder_path=SRC, ignore_patterns=SKIP, commit_message="Merged BF16 weights (Matbench fold 0)")
    api.upload_folder(repo_id=repo, folder_path=f"{SRC}/resume_adapter", path_in_repo="lora_adapter",
                      ignore_patterns=["README.md"], commit_message="LoRA adapter")
    aux = Path("/tmp/aux")
    aux.mkdir()
    for name, text in staged.items():
        (aux / name).write_text(text)
    api.upload_folder(repo_id=repo, folder_path=str(aux),
                      commit_message="Model card, harmony default template, task template, helpers, config")
    info = api.model_info(repo, files_metadata=True)
    files = sorted((s.rfilename, s.size) for s in info.siblings)
    total = sum(sz or 0 for _, sz in files)
    return f"user {who} | private {info.private} | {len(files)} files, {total / 1e9:.1f} GB\n" + "\n".join(
        f"  {n} {(sz or 0) / 1e6:.1f} MB" for n, sz in files)


@app.local_entrypoint()
def main(repo: str):
    staged = {p.name: p.read_text() for p in sorted(STAGE.iterdir()) if p.is_file()}
    print("staged:", sorted(staged))
    print(upload.remote(repo, staged))
