# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-E4B-it
- Best-use tracks: none
- Team lead: @skr3178
- Branch of the public fork that holds the final code: ft-gemma-uav

## What changed and why

We post-trained Gemma 4 E4B with Halo LoRA SFT to drive teams of drones in the MultiUAV-Plat simulator through its
29 tools, with the benchmark's own Agent4Drone agent, prompt and simulator unchanged. Training data: 345 episodes in
which open teacher models on Nebius Token Factory (DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, GLM-5.3-Flash, a few
DeepSeek-V4-Pro) completed a mission and the simulator's hidden checks all passed, on 105 newly generated sessions
(never the official benchmark). Training: Halo LoRA SFT (r 16, 2 epochs, 48K tokens) on one H200. It did not help:
this is a negative result. Code: `competition/uav_gemma/`.

## Result

Share of missions passed (every hidden simulator check) on 108 held-out tasks from the official benchmark sessions,
3 runs per side: base model 18.52%, ours 16.67% (passes: base 19, 20, 21; ours 17, 20, 17 of 108). Fresh missions
from the simulator's generators, 1 run: base 22, ours 16 of 108. The tuned model runs much longer tool loops and
timed out on 35-40 of 108 missions (base: none). Conditions: temperature 0.1, request seed = run seed, vLLM in Halo's
image vllm-0.32.0-1.3.1 with the LoRA on the base model, one A100 80GB (HF Jobs), simulator commit 1794e45. Every run:
`competition/uav_gemma/results/`.

## How to reproduce

```bash
python3 competition/uav_gemma/code/eval_command.py --model sangramrout/gemma-4-E4B-uav-lora --seed 0
```

One GPU, in Halo's vLLM image. We measured on an A100 80GB, which is not on the template's GPU list (no time to
re-measure on a listed one, so run.hardware is empty): 12-20 min for the base model, up to 87 min for ours. Run it
with `--model google/gemma-4-E4B-it` for the base. Training: `python3 competition/uav_gemma/code/launch_sft.py
competition/uav_gemma/configs/cfg_sft_full.json` (HF Jobs, Halo image blackwell-1.3.1). Model:
https://huggingface.co/sangramrout/gemma-4-E4B-uav-lora. Data: https://huggingface.co/datasets/sangramrout/uav-gemma-data.
Writeup: https://huggingface.co/spaces/sangramrout/gemma-4-e4b-uav-writeup.

## What it builds on

MultiUAV-Plat simulator, benchmark sessions, session generators and Agent4Drone agent (GPL-3.0, commit 1794e45,
https://github.com/zhangsheng93/MultiUAV-Plat, downloaded at run time); Gemma 4 E4B (Apache 2.0); GSM8K (MIT) and
IFEval (Apache 2.0) for the general check.

## Limits

Simulator only. The tuned model is worse than the base on the headline and loops on tools until timeouts. 345
training episodes is small, and the model copies the teachers' long episodes. General skills not re-measured for
the shipped adapter. A retry with operator-note rows passed 6 of 24 pilot missions, the same as base; not shipped.

## Acknowledgment

- Rules read and accepted by: @skr3178, 2026-12-07
