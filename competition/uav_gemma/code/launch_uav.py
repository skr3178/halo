"""Launch a MultiUAV-Plat teacher or student-eval job (cfg "image" + "vllm" for eval on a GPU flavor) on HF Jobs (10 Dec 2026, user's go; Halo credits).
    HF_HOME=/media/skr/storage/kaggle/halo/scratch/hf python3 launch_uav.py cfg.json [flavor] [timeout]"""
import json, os, sys
from pathlib import Path
from huggingface_hub import HfApi, create_repo, get_token, run_job
REPO = "sangramrout/uav-gemma-data"
HERE = Path(__file__).parent
cfg = json.load(open(sys.argv[1]))
flavor = sys.argv[2] if len(sys.argv) > 2 else "cpu-upgrade"
timeout = sys.argv[3] if len(sys.argv) > 3 else "90m"
create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
api = HfApi()
api.upload_folder(folder_path=str(HERE), path_in_repo="code", repo_id=REPO, repo_type="dataset",
                  allow_patterns=["*.py", "tasks*.json"], ignore_patterns=["launch_*.py"],
                  commit_message=f"code for {cfg['run']}")
key = {}
for line in open(os.path.expanduser("~/.nebius/token-factory.env")):
    line = line.strip().removeprefix("export ")
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1)
        key[k.strip()] = v.strip().strip('"').strip("'")
job = run_job(image=cfg.get("image", "ghcr.io/astral-sh/uv:python3.12-bookworm"),
              command=["bash", "-lc", "pip install -q huggingface_hub && "
                       f"hf download {REPO} --repo-type dataset --include 'code/*' {' '.join('--include ' + repr(p) for p in cfg.get('extra_download', []))} --local-dir /work/src -q && "
                       "python3 /work/src/code/hfjob_uav.py"],
              flavor=flavor, timeout=timeout, name=f"uav-{cfg['run']}",
              env={"JOB_CFG": json.dumps(cfg), "PYTHONUNBUFFERED": "1"},
              secrets={"HF_TOKEN": get_token(), **({} if cfg.get("vllm") else {"NEBIUS_API_KEY": key["NEBIUS_API_KEY"]})})
print(f"JOB {job.id} {job.url}")
