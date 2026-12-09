# Name that LLM on Ministral 3 8B (Halo, track ft-mistral): work in progress

Status (9 Dec 2026): private, not submitted. Numbers are on our dev split and will be replaced by one score on a
locked test set before submission.

**Task.** Given a text, name which of 18 AI models wrote it (authorship attribution; data from the Kaggle
competition "Name That LLM"). Metric: accuracy (= balanced accuracy here: each prompt has one text per model).

**Model.** `mistralai/Ministral-3-8B-Instruct-2512-BF16`, language model only (`scripts/modal_clf.py::make_textonly`
strips the vision tower so Halo's classification trainer accepts it), trained with Halo's classification trainer
(`halo launch classification`: last-token score head over 18 labels, LoRA r16/a32 on all attention and MLP
projections, score head trained in full).

**Recipe (current best, 61.9% dev accuracy vs 5.6% untrained):**
1. `scripts/prep_clf.py`: builds the training files. Stage-1 data = 118,577 Open Pool texts (filtered, max 6,700 per
   model) + the 2,159 official training texts twice; stage-2 data = the official texts only. Filters and counts in
   `data/clf_pool_manifest.json`; split (120 train / 30 dev prompts) in `data/split.json`.
2. Stage 1: `configs/ntl-clf-pool2.yaml`, 1 epoch, LR 1e-4, batch 32 (49 min on one B200).
3. Merge stage 1's adapter + score head into the base: `scripts/modal_clf.py::merge`.
4. Stage 2: `configs/ntl-clf-stage2.yaml`, 2 epochs on the official texts only, LR 5e-5 (4 min on one B200).
5. Score: `scripts/modal_clf.py::evaluate` (same rendering and tokens as Halo's trainer; checked on all dev texts).

Progress, costs and every run tried: `progress/progress.png`, `progress/PROGRESS.md`, `RESULTS.md`.
Earlier generative-SFT and model-choice runs: `configs/ntl-sft-*.yaml`, `scripts/modal_rank.py`, `scripts/brev_*.sh`.

**Data and licences.** Official texts: Kaggle "Name That LLM" competition data, CC BY-SA 4.0. Extra texts: Open Pool
(`crtproduction/name-that-llm-open-pool` v20 on Kaggle, CC BY-SA 4.0; its sources are CC BY 4.0, CC BY-SA 4.0 or
CC0, listed in `data/clf_pool_manifest.json`). The training files built from them are CC BY-SA 4.0.

**Compute.** Modal (B200 training, H100 scoring) and NVIDIA Brev (H100, model-choice tests), Halo competition credits.

Open before submission: locked test set and contamination check, final retrain with the test prompts held out, the
judges' eval command in Halo's image, untrained vs trained on the locked test.
