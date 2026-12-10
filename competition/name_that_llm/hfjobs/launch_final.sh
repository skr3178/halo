#!/usr/bin/env bash
# The FINAL training run of entry 3 as we ran it: Hugging Face Jobs, 1x RTX PRO 6000, Halo's public image, ~2.5-3 h.
# Needs the `hf` CLI, logged in. The job fetches this folder from a Hub repo you control (JOB_REPO, folder
# job_final/ holding hfjob_final.py and the two ntl-clf-final-*.yaml); set NTL_OUT_REPO to upload results there.
# We ran it with JOB_REPO=sangramrout/ntl-hfjobs-test and NTL_OUT_REPO=sangramrout/ministral3-8b-name-that-llm.
set -euo pipefail
JOB_REPO=${JOB_REPO:?set JOB_REPO to a Hub repo holding job_final/}
hf jobs run --detach --flavor rtx-pro-6000 --timeout 4h --name ntl-final --secrets HF_TOKEN \
  -e PYTHONPATH=/workspace -e HF_HOME=/work/hf -e TMPDIR=/work/tmp -e HALO_DATA_ROOT=/work -e HALO_IN_CONTAINER=1 \
  -e HF_XET_HIGH_PERFORMANCE=1 -e TOKENIZERS_PARALLELISM=false -e CUDA_DEVICE_MAX_CONNECTIONS=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e NTL_OUT_REPO="${NTL_OUT_REPO:-}" -e JOB_REPO="$JOB_REPO" \
  public.ecr.aws/whitecircle/halo:blackwell-1.3.0 \
  bash -c 'mkdir -p /work/tmp /work/src && python -c "import os; from huggingface_hub import snapshot_download as s; s(os.environ[\"JOB_REPO\"], allow_patterns=[\"job_final/*\"], local_dir=\"/work/src\")" && python /work/src/job_final/hfjob_final.py'
