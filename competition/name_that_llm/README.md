# Name That LLM on Ministral 3 8B (Halo, track ft-mistral)

Given a text, name which of 18 AI models wrote it. This is Ministral 3 8B post-trained with Halo's classification
trainer on the Kaggle "Name That LLM" texts plus 118,577 open-licence texts by the same 18 models.

| Locked test set: 540 texts, 30 prompts never seen in training | Accuracy |
|---|---|
| Untrained Ministral 3 8B (chance is also 5.6%) | 5.6% |
| TF-IDF + logistic regression, same training texts | 33.1% |
| Ours after stage 1 | 60.6% |
| **Ours, final (after stage 2)** | **61.1%** (330/540; 95% range 56.5–65.4%) |

- **Writeup:** https://huggingface.co/spaces/sangramrout/ministral3-name-that-llm-writeup
- **Model:** `sangramrout/ministral3-8b-name-that-llm`
- **Data:** `sangramrout/name-that-llm-halo-train`

## Evaluate (the judges' command)

```bash
python3 competition/name_that_llm/scripts/eval_command.py --model sangramrout/ministral3-8b-name-that-llm --seed 0
python3 competition/name_that_llm/scripts/eval_command.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 0
```

Runs in Halo's image (`blackwell-1.3.0`) on one GPU and needs no token.
- It reads the locked test set from `eval_data/`, checks every text against `test_lock.json`, and prints `ACCURACY`.
- It writes a JSON report with the 95% range (resampling prompts) and every prediction.
- Classifiers are scored by their score head. The base model is scored by the log-probability of each name as its
  reply.

## Train (the final run, as we ran it)

`bash competition/name_that_llm/hfjobs/launch_final.sh` runs on Hugging Face Jobs (1× RTX PRO 6000, about 2.5 h,
about $8). It runs `hfjobs/hfjob_final.py`:
1. a text-only copy of the base checkpoint;
2. the untrained and TF-IDF baselines;
3. stage 1, `halo launch classification hfjobs/ntl-clf-final-stage1.yaml`;
4. merge;
5. stage 2, `hfjobs/ntl-clf-final-stage2.yaml`;
6. one score on the test set.

`hfjobs/hfjob_publish.py` merged both stages into the published checkpoint and ran the eval command on it and on the
base model.

## Files

- **`scripts/eval_command.py`** and **`eval_data/`**: the judges' evaluation and the locked test set (CC BY-SA 4.0).
- **`scripts/prep_final.py`:** locks the test set, checks the overlap with training, and builds the final training
  files.
- **`scripts/prep_clf.py`:** the Open Pool filters (`data/clf_pool_manifest.json`).
- **`hfjobs/`:** the final run, its two Halo configs, and the publish and check job.
- **Development runs (dev split of 30 prompts, `data/split.json`):**
  - classifier configs: `configs/ntl-clf-*.yaml`;
  - SFT configs: `configs/ntl-sft-*.yaml`;
  - Modal and Brev drivers: `scripts/modal_*.py`, `scripts/brev_*.sh`;
  - results: `RESULTS.md`, `progress/` (accuracy against time and money, `progress.png`).

## Data and licences

- **Official texts:** Kaggle "Name That LLM" competition data (CC BY-SA 4.0).
- **Open Pool:** `crtproduction/name-that-llm-open-pool` v20 on Kaggle (CC BY-SA 4.0); its sources are CC BY 4.0,
  CC BY-SA 4.0 or CC0.
- **Two-stage idea:** pool first, then the official texts at LR 5e-5, from the public Kaggle notebook
  `nishantdahal/two-stage-lora-on-the-public-pool`.
- **Our training files and eval data:** CC BY-SA 4.0.
- **Code:** Apache-2.0.
