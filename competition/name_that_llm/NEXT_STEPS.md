# Name that LLM (3rd Halo entry, ft-mistral): status and potential next steps

Saved 9 Dec 2026, 12:35 IST, at the user's request. Status of step 3 updated below.

## Done
- Built the data split from the Kaggle training data: 120 prompts (2,159 texts) for training and 30 prompts kept out as dev (540 texts).
- Probed four untrained models, by reading their hidden states into a simple classifier. All scored 36–42%, a little above the simple word-count baseline (33.7%).
- Fine-tuned three models briefly in Halo (LoRA, 3 epochs, Modal B200). Gemma 4 26B was skipped, as agreed.
- Scored each model untrained and fine-tuned on the dev texts:
  - **Ministral 3 8B: 41.7%**, or **49.6%** with each of the 18 names used once per prompt. It also gets the company right 84% of the time. It's the only model that learned the task.
  - Qwen3-4B reached 11.9%, and Gemma 4 E4B 6.1% (chance level).
- Picked the ft-mistral track. None of the 14 public ft-mistral entries works on authorship, so the topic is unique there.
- Wrote three more Ministral configs: 14B Instruct, 8B Base, and 8B trained for 5 epochs.
- Installed Brev; the user logged in.
- Results are in `RESULTS.md` (this folder), and costs in `../buildops/runs/COSTS.md`. Spent before the Brev run: about $5 of Modal credit.

## Proposed next steps, in order
1. **Lock the test set (free).** Set aside about 30 prompts that are never used for decisions, and record their hashes.
2. **Contamination check (free).** Confirm that no text or prompt overlaps between training and test.
3. **Pick the model on Brev (about $8–10, one H100).** Run the 14B, 8B Base and 8B 5-epoch tests, judged on dev only.
   - **Done 9 Dec 15:01 IST** (~$9.20 Brev). No variant beat the pilot: 14B -7.2 pts, 8B 5 epochs -5.4, 8B Base -2.8 on plain accuracy (one-per-prompt: -2.8 / +1.3 / +2.0, all inside the noise). **Model for the entry: Ministral 3 8B Instruct, 3 epochs.** Details in RESULTS.md.
4. **Build the eval command the judges will run.** It should use vLLM in Halo's image, take `--seed`, and finish well within 2 hours.
5. **Get a confidence range (about $6–8).** Run 5-fold cross-validation by prompt.
6. **General-skills check (about $1–2).** IFEval and GSM8K, base vs fine-tuned; bar: within 2 points of the base model.
7. **Final score once (free).** Run the chosen model on the locked test set. Lead with the plain accuracy and give the "once per prompt" number second.
8. **By the 11 Dec freeze:** hand the numbers to the writeup.

Total about $15–20.

## Update 9 Dec 16:45 IST: classifier + extra data is the new model
- Halo classifier on Ministral 3 8B + 118,577 Open Pool texts: **0.594** dev accuracy (SFT pilot 0.417; +17.8 pts,
  95% CI +13.9 to +21.9). Details in RESULTS.md. Public notebook recipes: ../../name-that-llm/NOTEBOOK_RECIPES_2026-12-09.md.
- Candidate improvements from the public notebooks (proposed, not run): stage 2 on the official texts only (2 epochs,
  half LR; +8.6 pts in nishantdahal's notebook), more pool rows per label (12k), separate head LR, pool sampling by
  match_weight, truncating to ~24 of 34 layers.

## Lesson, 9 Dec 18:10 IST: data is the lever
- Same model, same LoRA, same dev set: official texts only 0.393, plus 118,577 Open Pool texts 0.594 (+20 pts).
  Public notebooks report the same (GoPain: "nearly all of the gain came from the data, not the model").
- "Officially more data" means openly licensed, documented data: the Open Pool is a community dataset on Kaggle
  (crtproduction/name-that-llm-open-pool v20, CC BY-SA 4.0; sources CC BY / BY-SA / CC0), NOT host data.
  Writeup wording: "public, openly licensed community data", with credit and the licence.
- We used 118,577 of the 315,272 pool texts that pass our filters (cap 6,700 per model). Cap 12,000 -> 202,492 texts
  (+71%), cap 20,000 -> 292,742. The weak classes have spare texts: glm-5.3 14,267, gpt-5.6-sol 21,468,
  gpt-5.6-luna 24,541, glm-5.3-flash 17,945; gemini-3.7-flash only 7,013 (already ~all used); qwen3.8-max 4,677 (all used).
- The filters remove pool texts near any official prompt (dev prompts included), so more pool data does not leak dev.
- Caveat from the forum: returns shrink fast, and off-style texts can hurt; closeness to the host's style matters as much.

## Plan, 9 Dec 18:35 IST: port the Kaggle recipe to Ministral (user: no side quests)
Source: ../../name-that-llm/NOTEBOOK_RECIPES_2026-12-09.md and FORUM_FINDINGS_2026-12-09.md (authors' claims, Qwen/Llama).
Take (fits Halo's classification trainer, config or data only):
1. Stage 2 on official texts only, 2 epochs, half LR (nishantdahal +8.6 pts). Halo's resume continues the same run,
   so stage 2 = merge the stage-1 adapter + head into the base, then a second `halo launch` from that model.
2. Fresh pool rows: 12k per label instead of 6.7k (sadamtorres 6k 0.634 -> 12k 0.652).
3. Sample pool rows by match_weight (+2.6 pts); gemini-3.7 rows from Vertex only (gen_route, +0.9).
4. Label smoothing 0.1 (Halo: loss_type label_smoothing_ce).
5. Same end token at training and inference (mismatch flipped 14% of predictions): free check.
Later, only if time (needs Halo code changes): head LR 10x LoRA LR; backbone cut to 60-75% depth + 8-depth pooling.
Skip: ensembles, GLM likelihood, once-per-prompt assignment, pseudo-labelling, kNN prompt centring.
Order: step A = idea 1 on today's best model (~$2) + idea 5; step B = retrain stage 1 with ideas 2-4, then stage 2
(~$10-12). Keep a change only if it gains >= 2 pts on the 540 dev texts.

## Step A done, 9 Dec 19:20 IST
- Stage 2 on the official texts: dev 0.594 -> **0.619** (+2.4 pts, 95% CI -0.6 to +5.2). Kept as the current best:
  base /mnt/halo/models/ministral3-8b-clf-stage1 + adapter ntl-clf-stage2/checkpoint-270. Token check clean (0 of 540).
- Packaging note: the judges' retrain becomes 2 launches + a merge; check whether Halo's own `merge-peft-adapters` tool
  handles a SEQ_CLS adapter + score head, so the recipe uses Halo tools only.
- Next: step B (retrain stage 1 with 12k fresh rows/label, match_weight sampling, Vertex-only gemini-3.7, label smoothing
  0.1; then stage 2), ~$10-12, needs the user's go.
