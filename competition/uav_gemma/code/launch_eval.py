"""Final grading on HF Jobs through eval_command.py itself (10 Dec 2026, user's go; Halo credits only).
    HF_HOME=/media/skr/storage/kaggle/halo/scratch/hf python3 launch_eval.py <tag> <model> <split> <seeds> [--general] [flavor] [timeout]
e.g. launch_eval.py base google/gemma-4-E4B-it heldout 0,1,2 --general
     launch_eval.py pilot_notes <adapter repo> heldout 0 --tasks_json=eval_data/pilot24_tasks.json a100-large 45m
Results go to the private data repo under runs/final_<tag>_<split>_s<seed>/ (eval_summary.json)."""
import sys
from pathlib import Path
from huggingface_hub import HfApi, get_token, run_job

REPO = "sangramrout/uav-gemma-data"
HERE = Path(__file__).parent
args = [x for x in sys.argv[1:] if not x.startswith("--")]
general = "--general" in sys.argv
extra = " ".join(f"--tasks_json {x.split('=', 1)[1]}" for x in sys.argv[1:] if x.startswith("--tasks_json="))
tag, model, split, seeds = args[:4]
flavor = args[4] if len(args) > 4 else "l40sx1"
timeout = args[5] if len(args) > 5 else "300m"
HfApi().upload_folder(folder_path=str(HERE), path_in_repo="code", repo_id=REPO, repo_type="dataset",
                      allow_patterns=["*.py", "tasks*.json", "eval_data/*", "general_data/*/*"],
                      ignore_patterns=["launch_*.py"], commit_message=f"code for final_{tag}_{split}")
loop = " && ".join(
    f"python3 /work/src/code/eval_command.py --model {model} --seed {s} --split {split} --out /work/out_{split}_s{s} "
    f"--opt /work/opt --upload_run final_{tag}_{split}_s{s}{' --general' if general and i == 0 else ''} {extra}"
    for i, s in enumerate(seeds.split(",")))
job = run_job(image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1",
              command=["bash", "-lc", "pip install -q huggingface_hub && "
                       f"hf download {REPO} --repo-type dataset --include 'code/*' --local-dir /work/src -q && {loop}"],
              flavor=flavor, timeout=timeout, name=f"uav-final-{tag}-{split}",
              env={"PYTHONUNBUFFERED": "1"}, secrets={"HF_TOKEN": get_token()})
print(f"JOB {job.id} {job.url}")
