# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
- Best-use tracks: modal, nebius, baseten
- Team lead: @skr3178
- Branch of the public fork that holds the final code: work

## What changed and why

Nemotron 3 Nano 4B, post-trained with Halo, writes a building's next-day heating and cooling plan: ten settings on
top of the building's default controller, from a building card, the weather forecast and an optional operator note.
The Smart Buildings simulator runs the day and scores the plan against the default plan (cost = 60% comfort, 20%
energy, 20% carbon). Training targets come from a simulator teacher (plan search, random-forest smoothing, three
refinement rounds). The recipe is Halo LoRA SFT, then Halo SMPO on safe-vs-blown-up plan pairs, then a 0.9 weight
blend with the base model, which keeps general skills near the base. Code: `competition/buildops/`.

## Result

Mean daily savings vs the building's default plan on the test set (193 building-days, 18 buildings never seen in
training): base model -2.44%, ours +26.78%, 3 runs per side on one H100, with no unsafe day for ours. Conditions: greedy (temperature 0, top_p 1),
reasoning off, one request at a time, vLLM prefix caching off, merged weights, Halo's vLLM image
vllm-0.32.0-1.3.0. Pre-registered sets, run once on L40S after the model was chosen on dev: fresh buildings +30.5% (base
-1.2%), unseen climate +24.0% (base -2.2%). Every run, with confidence intervals: `competition/buildops/results/`.

Large-model baselines on Baseten Model APIs, same prompt and test days, reasoning on: NVIDIA Nemotron 3.5 Super 120B
+14.1% and Nemotron 3 Ultra 550B +10.6%, each with 17-18% unsafe days, against +26.9% and 0% for our model on the
same run (`competition/buildops/results/baseten_baselines/`).

On H100 (14 Dec) all three runs per side came from a clean checkout of this commit with the model pulled from the
hub and gave the same plans on all 193 days; 4-8 min per run, vLLM start-up included (`results/final_eval/h100/`).
The earlier runs on L40S (9 Dec) were not bit-repeatable: ours +26.90%, +26.45%, +26.45% (mean +26.6%), base -2.66%,
-2.38%, -2.38% (mean -2.5%).

## How to reproduce

```bash
python3 competition/buildops/eval_command.py --model sangramrout/Nemotron-3-Nano-4B-BuildOps --seed 0
```

One GPU (we measured on an H100, 4-8 min per run; earlier on an L40S, ~10 min), in Halo's vLLM image; the command starts vLLM itself (or uses `VLLM_SERVER_URL`). Run it with
`--model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` for the base. Training, from the published data:
`bash competition/buildops/final_recipe.sh` in Halo's image (SFT, merge, SMPO, merge, blend; seed 0; one GPU).
Model: https://huggingface.co/sangramrout/Nemotron-3-Nano-4B-BuildOps. Training data:
https://huggingface.co/datasets/sangramrout/buildops-nemotron-train. Writeup:
https://huggingface.co/spaces/sangramrout/buildops-nemotron-writeup. X post:
https://x.com/skr3178/status/2130658149053124649.

## What it builds on

The Smart Buildings simulator and starter kit (Apache-2.0), https://github.com/smart-buildings-2026/starter-kit,
commit 1fb75606d12e016463fbc63de704967c5b2bf9d5.

## Limits

Simulator only; not tried in a real building. The model ignores the operator notes (removing them changes nothing).
Its safety was measured with greedy decoding only (sampled at temperature 0.6, the SMPO model it blends was unsafe
on 3.5% of dev days), so it ships greedy. Single-answer savings stay well under
what simulator-checked search reaches (+50% with 32 tries). General knowledge not measured; IFEval 0.6 points under
the base.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @skr3178, 2026-12-07
