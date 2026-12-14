"""Start the real SFT job on HF Jobs (10 Dec 2026, user's go "go ahead for all"; Halo credits only).
    HF_HOME=/media/skr/storage/kaggle/halo/scratch/hf python3 launch_sft.py cfg.json [timeout]
Uploads hfjob_sft.py (and ../uav_data/build_sft.py) to code/ of the private dataset repo, then runs the job in
Halo's Blackwell image on one RTX PRO 6000."""
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, get_token, run_job

HERE = Path(__file__).parent
REPO = "sangramrout/uav-gemma-data"
cfg = json.load(open(sys.argv[1]))
timeout = sys.argv[2] if len(sys.argv) > 2 else "4h"
api = HfApi()
api.upload_file(path_or_fileobj=str(HERE / "hfjob_sft.py"), path_in_repo="code/hfjob_sft.py", repo_id=REPO,
                repo_type="dataset")
api.upload_file(path_or_fileobj=str(HERE.parent / "uav_data/build_sft.py"), path_in_repo="code/build_sft.py",
                repo_id=REPO, repo_type="dataset")
job = run_job(
    image="public.ecr.aws/whitecircle/halo:blackwell-1.3.1",
    command=["bash", "-lc", f"hf download {REPO} code/hfjob_sft.py --repo-type dataset --local-dir /work/boot -q && "
                            "python /work/boot/code/hfjob_sft.py"],
    flavor=cfg.get("flavor", "rtx-pro-6000"), timeout=timeout, name=f"uav-sft-{cfg['name']}",
    env={"HF_HOME": "/work/hf", "HF_XET_HIGH_PERFORMANCE": "1", "JOB_CFG": json.dumps(cfg)},
    secrets={"HF_TOKEN": get_token()},
)
print(f"JOB {job.id} {job.url}")
