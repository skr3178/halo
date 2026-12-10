# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal
- Team lead: @skr3178
- Branch of the public fork that holds the final code: ft-mistral-name-that-llm

## What changed and why

We post-trained Ministral 3 8B to name which of 18 AI models wrote a given text, using data from the Kaggle
competition "Name That LLM". We used Halo's classification trainer (`halo launch classification`) on the language
model only, with an 18-way score head on the last token and LoRA r16 on every attention and MLP projection.
- **Stage 1:** one epoch on 118,577 open-licence texts by the same 18 models (the Open Pool) plus the official texts.
- **Stage 2:** the stage-1 model merged, then two more epochs on the official texts only, at half the learning rate.

More and more varied texts gave the gain. Generative SFT, a 14B model and longer training all scored lower in our
development runs. Code: `competition/name_that_llm/`.

## Result

Accuracy naming the author of each text in a test set we locked before scoring any trained model on it. The set has
540 texts: 30 prompts × 18 authors, and none of the prompts or texts appears in training.

- Base model: 5.6% (it reads the text and replies with an author; each name is scored by its log-probability).
- Ours: 61.1% (330 of 540; 95% range 56.5–65.4% from resampling the 30 prompts). After stage 1 alone: 60.6%.
  (Inside the training run the unmerged adapter scored 61.3%; merging into bf16 weights changes 3 of 540 predictions.)
- Chance is 5.6%. A TF-IDF + logistic-regression baseline on the same training texts scores 33.1%.

Measured with argmax scoring (no sampling) in bf16, max 512 tokens per text, on 1× RTX 6000 PRO in Halo's image
blackwell-1.3.0. Each model was run with 3 seeds; the score has no randomness, so the seeds give the same number.

## How to reproduce

```bash
python3 competition/name_that_llm/scripts/eval_command.py --model sangramrout/ministral3-8b-name-that-llm --seed 0
# base model:
python3 competition/name_that_llm/scripts/eval_command.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 0
```

- **Eval:** 1 GPU (RTX 6000 PRO), about 4 minutes per model including download. No token needed.
- **Training:** `bash competition/name_that_llm/hfjobs/launch_final.sh` (Hugging Face Jobs, 1× RTX PRO 6000, about
  2.5 h). It needs the public data `sangramrout/name-that-llm-halo-train` (folder `final/`).

Model: https://huggingface.co/sangramrout/ministral3-8b-name-that-llm. Training data:
https://huggingface.co/datasets/sangramrout/name-that-llm-halo-train. Writeup:
https://huggingface.co/spaces/sangramrout/ministral3-name-that-llm-writeup. X post:
https://x.com/skr3178/status/2131098028174106883.

## What it builds on

- **Official texts:** Kaggle "Name That LLM" competition data (CC BY-SA 4.0).
- **Extra texts:** the Open Pool, `crtproduction/name-that-llm-open-pool` v20 on Kaggle (CC BY-SA 4.0). Its sources
  are listed in `competition/name_that_llm/data/clf_pool_manifest.json`.
- **Two-stage idea:** pool first, then the official texts at LR 5e-5. It comes from the public Kaggle notebook
  `nishantdahal/two-stage-lora-on-the-public-pool`.

## Limits

- It only knows its 18 authors; a text by any other model still gets one of the 18 names.
- Texts are cut at 512 tokens.
- One locked split of 30 prompts (about ±4 points); no cross-validation.
- Weakest on the GLM pair and the gpt-5.6 family, which write alike.
- It outputs a label only, so safety and general ability were not measured.

## Acknowledgment

- Rules read and accepted by: @skr3178, 2026-12-07
