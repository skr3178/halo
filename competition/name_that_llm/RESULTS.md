# Name that LLM as a Halo entry: raw vs short fine-tune (9 Dec 2026; Ministral variants added 15:00 IST)

Same split for everything: 120 train prompts (2,159 texts), scored on 540 texts from 30 unseen prompts. 18 labels, chance = 0.056.
Each cell: **accuracy / macro F1 / company accuracy**. Bar to beat: TF-IDF + logistic regression **0.337 / 0.330 / 0.678**.

- **Raw: probe** = untrained model reads each text; mean-pooled hidden states + logistic regression. "Fixed setting" = all 4 depths, C=0.1 for every model (fair); "best setting" = best of 15 depth/C choices picked on the dev set (flattering).
- **Raw: rank 18 names** = untrained model, chat prompt, each of the 18 names scored by log-probability, highest wins.
- **Fine-tuned** = LoRA r16, 3 epochs, LR 2e-4 in Halo on a Modal B200, then the same 18-name ranking. "+ one per model per prompt" forces each of the 18 names to be used once within each prompt (only valid if the test also has every model once per prompt).
- Gemma 4 26B-A4B: raw only (fine-tune skipped by the user: too big).

| Model (track) | Raw: probe, fixed setting | Raw: probe, best setting | Raw: rank 18 names | Fine-tuned: rank 18 names | Fine-tuned: rank + one per model per prompt |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 (ft-hf) | 0.378 / 0.377 / 0.691 | 0.387 / 0.382 / 0.707 | 0.065 / 0.018 / 0.272 | 0.119 / 0.076 / 0.409 | 0.143 / 0.143 / 0.520 |
| Ministral 3 8B (ft-mistral) | 0.415 / 0.416 / 0.743 | 0.422 / 0.423 / 0.759 | 0.056 / 0.012 / 0.269 | 0.417 / 0.405 / 0.778 | 0.496 / 0.496 / 0.841 |
| Gemma 4 E4B (ft-gemma) | 0.369 / 0.367 / 0.711 | 0.394 / 0.396 / 0.713 | 0.054 / 0.024 / 0.222 | 0.061 / 0.017 / 0.231 | 0.033 / 0.033 / 0.178 |
| Gemma 4 26B-A4B (ft-gemma) | 0.363 / 0.353 / 0.700 | 0.378 / 0.370 / 0.707 | — | — | — |
| Ministral 3 8B, 5 epochs (ft-mistral) | — | — | — | 0.363 / 0.372 / 0.794 | 0.509 / 0.509 / 0.826 |
| Ministral 3 14B Instruct (ft-mistral) | — | — | 0.044 / 0.009 / 0.241 | 0.344 / 0.309 / 0.754 | 0.469 / 0.469 / 0.837 |
| Ministral 3 8B Base (+ Instruct chat template) (ft-mistral) | — | — | 0.054 / 0.006 / 0.278 | 0.389 / 0.377 / 0.763 | 0.517 / 0.517 / 0.841 |
| Ministral 3 8B CLASSIFIER, official texts only (ft-mistral) | — | — | — | 0.393 / 0.377 / 0.748 | 0.593 / 0.593 / 0.861 |
| Ministral 3 8B CLASSIFIER, + 118,577 Open Pool texts (ft-mistral) | — | — | — | 0.594 / 0.590 / 0.854 | 0.769 / 0.769 / 0.920 |
| *TF-IDF + logistic regression (bar)* | *0.337 / 0.330 / 0.678* | | | | *0.424 / 0.424 / 0.731* |

Scripts: scripts/modal_probe.py, scripts/modal_train.py + configs/, scripts/modal_rank.py, scripts/results.py (rebuilds this table).
Earlier greedy result for the Qwen fine-tune (free generation, collapsed onto 4 answers): 0.106 / 0.038 / 0.470.

## Reading (9 Dec, ~01:25 IST)
- **Ministral 3 8B is the only model the short fine-tune helped:** 0.056 raw -> 0.417 fine-tuned (rank 18 names), 0.496 with
  one name per model per prompt, against the TF-IDF bar of 0.337 / 0.424 scored the same ways. Company right 0.841.
- **Gemma 4 E4B fine-tune learned nothing useful:** 0.061 (near chance 0.056). Its training loss sat at ~0.27 from the first
  ~40 steps to the end (format learned, authors not). Qwen3-4B: 0.119.
- **Raw probes** (no training): all four 0.36-0.42, only a few points over TF-IDF. Untrained models naming the author
  directly: chance level (0.054-0.065), as expected (the 18 names mean nothing to them).
- Caveats: one split, 540 texts (±~2 points standard error on accuracy); the "best setting" probe column and the TF-IDF
  C were chosen without a separate validation set.

Costs (Modal, Halo credit, 9 Dec): probe ~$0.50; Ministral + Gemma training ~$1.50 (+ a few cents for Gemma's failed
SDPA start); ranking evals ~$1.50. Pilot total incl. 8 Dec q1: ~$5.

## Ministral variants on Brev (9 Dec, 13:00-15:01 IST, 1x H100 PCIe)

Same split, recipe and scoring as the 8B pilot (LoRA r16, LR 2e-4, Halo hopper-1.3.0 image); only the named thing
changes. Scripts: scripts/brev_run.sh (VM side), scripts/brev_rank.py + modal_rank_core.py (scoring copied unchanged
from modal_rank.py), scripts/brev_collect.sh; logs and adapter configs in runs/brev/.

Paired difference vs the 8B Instruct 3-epoch pilot, on the same 540 texts (95% CI: bootstrap over the 30 prompts):

| Variant | Plain accuracy | One name per model per prompt |
|---|---|---|
| 8B Instruct, 5 epochs | -5.4 pts [-9.6, -1.1] | +1.3 pts [-3.3, +6.1] |
| 14B Instruct, 3 epochs | -7.2 pts [-11.7, -3.0] | -2.8 pts [-8.3, +3.3] |
| 8B Base + Instruct chat template, 3 epochs | -2.8 pts [-6.3, +0.7] | +2.0 pts [-1.7, +5.9] |

- **No variant beats the 8B Instruct 3-epoch pilot.** The rule set before the run (keep the pilot unless a variant
  wins by more than ~2 points) keeps **Ministral 3 8B Instruct, 3 epochs** as the model for the entry.
- Bigger is not better here: the 14B is significantly worse on plain accuracy. Training longer (5 epochs) is also
  worse on plain accuracy; it ranks the texts within a prompt about as well but its raw answers lean on some names
  (overfitting/calibration), which the one-per-prompt step corrects.
- The Base model is level with the Instruct model (the differences are inside the noise), so chat tuning does not get
  in the way; Instruct stays, being the simpler story (no borrowed chat template).
- Training times on the H100 PCIe: 8B 5 epochs 20 min, 14B 17 min, 8B Base 12 min; scoring 5-12 min per model.
  Cost: ~2 h x $4.55 = ~$9.20 of Brev credit (28 min of it the instance boot); instance deleted at 15:01.

### Why the bigger / longer-trained models score lower (diagnosis, 9 Dec 15:15 IST)

Each true label has 30 of the 540 dev texts. Predicted-label counts and probability quality (dev NLL of the true
label under softmax over the 18 label scores; lower is better):

| Variant | Most-predicted label (count) | Mean top probability | Dev NLL | Final train loss (last 3 logs) |
|---|---|---|---|---|
| 8B Instruct, 3 epochs | claude-opus-4-8 / gemini-3.6-flash (44 each) | 0.43 | 1.60 | 0.81-0.87 |
| 8B Instruct, 5 epochs | claude-fable-5 (81) | 0.74 | 2.75 | 0.72-0.74 |
| 14B Instruct, 3 epochs | gemini-3.6-flash (106) | 0.41 | 1.65 | 0.78-0.83 |
| 8B Base, 3 epochs | gemini-3.7-flash (70) | 0.44 | 1.61 | 0.87-0.93 |

- 14B: its probabilities are about as good as the 8B's (NLL 1.65 vs 1.60), but it pours 106 texts onto one label
  (3.5x the true count). That bias costs plain accuracy; the one-per-prompt step removes it, and the gap then shrinks
  to -2.8 pts (not significant).
- 5 epochs: classic overfitting: lower train loss, overconfident (top probability 0.74) and much worse NLL (2.75).
- The recipe (LR 2e-4, LoRA r16, 3 epochs) was set for the small models and not re-tuned for the 14B, which fits the
  training set faster. Capacity does not look like the bottleneck: untrained, Gemma 4 26B's probe was no better than
  Gemma 4 E4B's (0.363 vs 0.369). One split and one training seed per variant.

## Classifier pilot (9 Dec, 15:30-16:41 IST, Modal B200 + H100)

Halo classification trainer (AutoModelForSequenceClassification -> Ministral3ForSequenceClassification, last-token
score head), LoRA r16 + score head, on a text-only copy of Ministral 3 8B Instruct (scripts/modal_clf.py: identical
logits to the original). Rows = short fixed system message + the text as the user turn. Same 540 dev texts.

| Model | Accuracy | Macro F1 | Company | Once per prompt |
|---|---|---|---|---|
| SFT pilot (writes the name), official only | 0.417 | 0.405 | 0.778 | 0.496 |
| Classifier, official only (2,159 texts, 3 epochs) | 0.393 | 0.377 | 0.748 | 0.593 |
| Classifier + Open Pool, checkpoint at 26% of the epoch | 0.431 | 0.395 | 0.780 | 0.613 |
| **Classifier + 118,577 Open Pool texts (1 epoch, 3,841 steps)** | **0.594** | **0.590** | **0.854** | 0.769 |

- vs the SFT pilot, paired over the 30 dev prompts: **+17.8 pts [+13.9, +21.9]**. Level with the best public single
  8B reader (Qwen3-8B two-stage, 0.614 OOF; dhruvtibarewal), with a stock last-token head and no stage 2 yet.
- The gain is the data, not the head: the same classifier on official texts only scores 0.393.
- Most of the gain arrives late in the epoch (0.431 at 26%), as the learning rate decays.
- Weakest classes: glm-5.3 0.20, glm-5.3-flash 0.37, gpt-5.6-sol 0.37, gpt-5.6-luna 0.37, gemini-3.7-flash 0.40.
- Cost: ~$8.50 (text-only copy $0.30, official run ~$0.60, pool run 1 stopped at 29% by a session restart ~$1.70,
  pool run 2 ~$5.30, evals ~$0.60). Data: data/clf_pool_manifest.json (filters, counts, source licences).

## Step 1 of the Kaggle recipe: stage 2 on the official texts (9 Dec, 19:05-19:20 IST, Modal)
Recipe from the public notebooks (nishantdahal, dhruvtibarewal): after the pool stage, train again on the official
texts only. Halo's resume continues the same run, so: (a) `modal_clf.py::merge` merged the pool run's adapter + score
head (ntl-clf-pool2/checkpoint-3841) into the text-only base, fp32 merge saved in bf16, at
/mnt/halo/models/ministral3-8b-clf-stage1; dev accuracy 0.594 with the adapter, 0.591 merged (98.3% same predictions,
max logit diff 0.09); (b) `configs/ntl-clf-stage2.yaml`: fresh LoRA r16 + the score head (starting from stage 1's) on the
2,159 official texts, 2 epochs, LR 5e-5, otherwise as the official run; 270 steps, 3.8 min B200, loss 0.58 -> ~0.15.

| Model | Dev accuracy | Company | vs pool run (paired, 30 prompts, 10k resamples) |
|---|---|---|---|
| Classifier + Open Pool (pool run, ckpt 3841) | 0.594 | 0.854 | |
| **+ stage 2 on official texts** (ntl-clf-stage2/checkpoint-270) | **0.619** | 0.867 | **+2.4 pts, 95% CI -0.6 to +5.2**; 95 of 540 predictions changed |

- Passes the +2-point bar on the point estimate, but the CI includes 0: likely real, not proven. The notebooks reported
  +8.6 from a 35k-pool start; our stage 1 already mixed the official texts in (x2), which may explain the smaller gain.
- Per label (30 texts each, one text = 3.3 pts, so noisy): weak classes up (glm-5.3 0.20 -> 0.33, glm-5.3-flash
  0.37 -> 0.53, gpt-5.6-luna 0.37 -> 0.53, gpt-5.5 0.53 -> 0.60), Claude down (claude-fable-5 0.47 -> 0.37,
  claude-opus-4-6 0.87 -> 0.77); gpt-5.6-sol 0.37 and gemini-3.7-flash 0.37 still the weakest.
- Token check (Kaggle lesson: an end-token mismatch flipped 14% of predictions in one notebook): our scorer's ids equal
  Halo's training path (tokenize_classification_row) on all 540 dev texts, 0 mismatched; every text ends in [/INST];
  pad id 11, eos id 2; none truncated at 512 (max 365 tokens).
- Only the planned 2-epoch checkpoint was scored (the 1-epoch checkpoint-135 was not, to avoid picking on dev).
- Cost ~$1 (merge 77 s H100, training 3.8 min B200, eval 49 s H100, plus container start-up).

## FINAL: locked test (10 Dec, HF Jobs, 1x RTX PRO 6000)
Frozen recipe retrained on the 120 non-test prompts and scored once on the locked test (30 prompts, 540 texts, seed
20261210, lock sha256 4262e186...). Job ntl-final2 6b1a69dc27757469b9724dca, 153.2 min, $7.02 (the first attempt,
6b199eec..., lost its stage 1 adapter to a README upload error after 147.2 min, $6.75; the test was not scored).
Files: sangramrout/ministral3-8b-name-that-llm `final/` (adapters, results.json, test_predictions.json, logs).

| Model | Test accuracy | 95% range (prompt resamples) |
|---|---|---|
| Untrained Ministral 3 8B (log-prob of the 18 names) | 0.056 (30/540) | 0.048-0.063 |
| TF-IDF + logistic regression | 0.331 (179/540) | 0.291-0.374 |
| Stage 1: classifier + Open Pool, 1 epoch (stage 1 train loss 1.391) | 0.606 (327/540) | 0.556-0.652 |
| **Stage 2: + 2 epochs official only (final)** | **0.613 (331/540)** | **0.567-0.656** |

- Dev predicted 0.619; test 0.613, well inside the range. Right maker for 82.8% of texts (stage 1: 83.5%).
- Stage 2 vs stage 1, paired: +0.7 pts, 95% CI -2.8 to +4.1 (10k prompt resamples); 99 of 540 predictions changed.
  Same pattern as dev: glm-5.3-flash +17, glm-5.3 +13, gpt-5.6-luna +13 pts; claude-fable-5 -13, gpt-5.6-terra -17.
- Easiest: claude-opus-5 0.90, gemini-3.1-pro-preview 0.87, qwen3.8-max 0.83. Hardest: claude-fable-5 0.30,
  glm-5.3-flash 0.30, glm-5.3 0.37. Top confusions: gemini-3.7-flash <-> gemini-3.8-flash 20, glm-5.3 <-> claude-fable-5
  15, glm-5.3-flash -> glm-5.3 8.
- Untrained model answers claude-opus-4-8 for 513 of 540 texts. Longest test text 349 tokens; none truncated.

### Recreation check (10 Dec, job ntl-publish 6b1a90e127757469b972db81, 320 s, ~$0.24)
- Merged stage 2 into bf16 (pad 11) and ran eval_command.py as the judges will.
- Merged model: **0.611 (330/540)**, 95% range 0.565-0.654. vs the run's adapter 0.613: 3 predictions flip (bf16
  merge rounding; 2 were wrong both ways, 1 correct -> wrong, gpt-5.6-terra 0.533 -> 0.500). Headline = 0.611.
- Merged vs stage 1, paired: +0.56 pts, 95% CI -3.1 to +3.9. 210 errors; lab-level accuracy 82.8%.
- Base model, no token: 0.056 (30/540), same as the run; 3.5 min including download.
- Upload of the merged model FAILED: HF private storage limit on the account; the Hub eval was not run.
  Reports: model repo final/eval_check/.
