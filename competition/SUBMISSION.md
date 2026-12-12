# Submission


## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b (trained from the BF16 copy unsloth/gpt-oss-20b-BF16)
- Best-use tracks: modal, nebius
- Team lead: @skr3178
- Writeup: https://huggingface.co/spaces/sangramrout/gpt-oss-20b-bandgap-writeup
- X post: https://x.com/skr3178/status/2131098365740081189
- Branch of the public fork that holds the final code: `ft-gpt-oss-matbench` (https://github.com/skr3178/halo/tree/ft-gpt-oss-matbench)

## What changed and why

gpt-oss-20b is post-trained with Halo (LoRA SFT, r 16, attention + expert projections) to predict experimental
properties of inorganic materials from the chemical formula: Matbench's four formula-only tasks (band gap, metal or
not, metallic-glass formation, steel yield strength). Each prompt gives the composition, the computed band gaps that
four open DFT databases report for it (Materials Project, Alexandria, SNUMAT, JARVIS), and the measured values of the
10 most similar training compounds. 8,662 text-mined literature band gaps (Dong & Cole 2022) add training rows, and
2,268 of the base model's own answers to general prompts are mixed in to protect general skills. The untrained model
answers with large errors; the tuned model answers in 2-4 tokens.

## Result

Band-gap MAE on Matbench expt_gap, split-0 test (921 compounds): **0.784 eV untrained → 0.262 eV tuned** (−67%).
Same prompt and gpt-oss multiturn template for both, vLLM 0.32 in the Halo image, greedy, 32 tokens, 3 runs
(request seeds 0-2), 1 x H100, training seed 0.

- Matbench expt_is_metal test, ROC AUC: 0.948 → 0.993
- Matbench glass test, ROC AUC: 0.827 → 0.939
- Matbench steels test, MAE: 115.0 → 114.9 MPa (63 steels; no significant change)
- Fresh literature compounds (139), band-gap MAE: 1.757 → 0.468 eV
- Blind literature compounds (451, never used for any choice), band-gap MAE: 1.887 → 0.611 eV
- General check, reasoning on: IFEval 0.798 → 0.769, GSM8K 0.943 → 0.940 (neither drop significant); tool use unchanged

## How to reproduce

```bash
python3 competition/matbench_bandgap/scripts/eval_command.py --model sangramrout/gpt-oss-20b-Halo-BandGap --seed 0
# same with --model unsloth/gpt-oss-20b-BF16 for the baseline; seeds 0, 1, 2
```

Run it in Halo's vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one GPU; it starts vLLM itself (or uses `VLLM_SERVER_URL`).

Checkpoints: https://huggingface.co/sangramrout/gpt-oss-20b-Halo-BandGap (`main` = epoch 1, submitted; branch `epoch2`;
LoRA adapters in `epoch1/`, `epoch2/`). Data: https://huggingface.co/datasets/sangramrout/gpt-oss-20b-Halo-BandGap-data

Training: `halo launch sft competition/matbench_bandgap/configs/matbench-gptoss-sft-v3.yaml` in the Halo
hopper-1.3.0 image, 1 x H100, 45 min (2 epochs, 1,326 steps). Data: `scripts/build_v2.py --hints all --dc --holdout`
then `scripts/assemble_v3.py`; the rebuild reproduces the training file byte for byte.

## What it builds on

Matbench v0.1 data (Dunn et al. 2020); Dong & Cole (2022) text-mined band gaps; computed band gaps from Materials
Project, Alexandria, SNUMAT and JARVIS; GSM8K and IFEval prompts for the general check. Licences: writeup, "Third-party models and data".

## Limits

Steels is too small (63 test steels) to show an effect. The prompts use computed DFT gaps and literature values, so
the scores are not comparable with Matbench's formula-only leaderboard. Only split 0 was trained. The pre-registered
epoch rule picked epoch 2 (validation MAE 0.285 vs 0.308 eV); epoch 1 is shipped because epoch 2 loses 9 points of
IFEval.

## Acknowledgment

- Rules read and accepted by: @skr3178, 2026-12-07
