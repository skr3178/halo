"""Upload a checkpoint folder from the buildops-halo Modal volume to a Hugging Face repo (9 Dec 2026).

    HF_TOKEN=... modal run buildops/modal_hf_upload.py --src /mnt/halo/checkpoints/buildops-blend90 \
        --repo <user>/<model> --card hf_staging/model/README.md

The token goes to the container as an ephemeral Modal secret (not stored in Modal, never printed).
"""
import os

import modal

app = modal.App("buildops-hf-upload")
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.0", "hf_xet")
volume = modal.Volume.from_name("buildops-halo", version=2)


@app.function(image=image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, timeout=3600,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})])
def upload(src: str, repo: str, card: str, message: str) -> str:
    from pathlib import Path

    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    Path("/tmp/README.md").write_text(card)
    api.upload_folder(repo_id=repo, folder_path=src, commit_message=message, ignore_patterns=["README.md"])
    c = api.upload_file(path_or_fileobj="/tmp/README.md", path_in_repo="README.md", repo_id=repo,
                        commit_message="Model card")
    files = sorted(f for f in api.list_repo_files(repo))
    return f"{c}\n{files}"


@app.local_entrypoint()
def main(src: str, repo: str, card: str, message: str = "Final model weights"):
    print(upload.remote(src, repo, open(card).read(), message))
