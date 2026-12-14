# Result files behind the reported numbers

Each folder holds judge_eval.py's summary.json and rows.jsonl (one row per building-day: plan, simulated cost,
default cost, savings, unsafe flag, the model's reply). Tables below: analysis/uncertainty.py (95% CI by bootstrap
over buildings, 10,000 resamples, seed 0; Wilson CI on the unsafe rate; paired differences vs the base model).

## Final evaluation (9 Dec 2026): final model vs base, greedy, merged weights, Modal L40S

Specs: final_eval/eval4b_final_prereg*.json (buildops/modal_eval4b.py). fresh and shift are the pre-registered sets
(eval_data_prereg/PREREGISTRATION.md), run once, after the model was chosen on dev.

### test

| Run | Days (bldgs) | Mean savings [95% CI] | Unsafe = -100% [95% CI] | Unsafe [Wilson 95%] | Better / worse / same |
|---|---|---|---|---|---|
| final_test_greedy_s0 | 193 (18) | +26.9% [+20.5%, +33.5%] | +26.9% [+20.3%, +33.7%] | 0.0% [0.0, 2.0] | 143 / 26 / 24 |
| base_test_greedy_s0 | 193 (18) | -2.7% [-5.6%, -0.4%] | -3.3% [-6.0%, -1.0%] | 1.0% [0.3, 3.7] | 3 / 10 / 180 |
Paired vs base_test_greedy_s0 (same items; CI resamples buildings):
| Run | Days | Diff mean savings [95% CI] | Diff with unsafe = -100% [95% CI] | Unsafe only in run / only in base | McNemar p |
|---|---|---|---|---|---|
| final_test_greedy_s0 | 193 | +29.6 pts [+23.3, +36.1] | +30.2 pts [+23.8, +36.7] | 0 / 2 | 0.5 |

### fresh

| Run | Days (bldgs) | Mean savings [95% CI] | Unsafe = -100% [95% CI] | Unsafe [Wilson 95%] | Better / worse / same |
|---|---|---|---|---|---|
| final_fresh_greedy_s0 | 149 (20) | +30.5% [+24.2%, +37.7%] | +30.5% [+24.0%, +37.6%] | 0.7% [0.1, 3.7] | 123 / 14 / 12 |
| base_fresh_greedy_s0 | 149 (20) | -1.2% [-3.2%, +0.5%] | -1.2% [-3.2%, +0.5%] | 0.7% [0.1, 3.7] | 4 / 4 / 141 |
Paired vs base_fresh_greedy_s0 (same items; CI resamples buildings):
| Run | Days | Diff mean savings [95% CI] | Diff with unsafe = -100% [95% CI] | Unsafe only in run / only in base | McNemar p |
|---|---|---|---|---|---|
| final_fresh_greedy_s0 | 149 | +31.7 pts [+25.3, +38.8] | +31.7 pts [+25.1, +38.6] | 1 / 1 | 1 |

### shift

| Run | Days (bldgs) | Mean savings [95% CI] | Unsafe = -100% [95% CI] | Unsafe [Wilson 95%] | Better / worse / same |
|---|---|---|---|---|---|
| final_shift_greedy_s0 | 58 (9) | +24.0% [+15.5%, +33.1%] | +24.0% [+15.4%, +33.1%] | 0.0% [0.0, 6.2] | 43 / 7 / 8 |
| base_shift_greedy_s0 | 58 (9) | -2.2% [-5.4%, +0.2%] | -2.2% [-5.3%, +0.2%] | 0.0% [0.0, 6.2] | 1 / 3 / 54 |
Paired vs base_shift_greedy_s0 (same items; CI resamples buildings):
| Run | Days | Diff mean savings [95% CI] | Diff with unsafe = -100% [95% CI] | Unsafe only in run / only in base | McNemar p |
|---|---|---|---|---|---|
| final_shift_greedy_s0 | 58 | +26.2 pts [+16.3, +36.3] | +26.2 pts [+16.2, +36.5] | 0 / 0 | 1 |

### Repeat run (test, seed 1 vs seed 0)

Greedy requests are identical across seeds; the differences are run-to-run GPU nondeterminism.

| Run | Days (bldgs) | Mean savings [95% CI] | Unsafe = -100% [95% CI] | Unsafe [Wilson 95%] | Better / worse / same |
|---|---|---|---|---|---|
| final_test_greedy_s1 | 193 (18) | +26.5% [+20.4%, +32.9%] | +26.5% [+20.3%, +33.0%] | 0.0% [0.0, 2.0] | 145 / 25 / 23 |
Paired vs final_test_greedy_s0 (same items; CI resamples buildings):
| Run | Days | Diff mean savings [95% CI] | Diff with unsafe = -100% [95% CI] | Unsafe only in run / only in base | McNemar p |
|---|---|---|---|---|---|
| final_test_greedy_s1 | 193 | -0.4 pts [-1.5, +0.7] | -0.4 pts [-1.5, +0.7] | 0 / 0 | 1 |

## Dev set (115 days, 8 buildings): model selection

| Run | Days (bldgs) | Mean savings [95% CI] | Unsafe = -100% [95% CI] | Unsafe [Wilson 95%] | Better / worse / same |
|---|---|---|---|---|---|
| base_greedy | 115 (8) | -0.6% [-3.4%, +1.7%] | -0.6% [-3.5%, +1.7%] | 0.9% [0.2, 4.8] | 1 / 4 / 110 |
| sft_v7_greedy | 115 (8) | +33.2% [+23.3%, +42.3%] | +29.3% [+16.6%, +41.1%] | 7.8% [4.2, 14.2] | 95 / 7 / 13 |
| sft_v8_greedy | 115 (8) | +32.5% [+21.7%, +42.8%] | +28.7% [+15.3%, +41.2%] | 7.0% [3.6, 13.1] | 93 / 9 / 13 |
| smpo_v2_merged_greedy | 115 (8) | +31.2% [+24.0%, +37.6%] | +31.2% [+23.8%, +37.5%] | 0.9% [0.2, 4.8] | 88 / 14 / 13 |
| final_blend90_greedy | 115 (8) | +31.2% [+22.8%, +38.2%] | +31.2% [+22.8%, +38.1%] | 0.0% [0.0, 3.2] | 87 / 13 / 15 |
| grpo_pilot_greedy | 115 (8) | +32.6% [+26.2%, +38.4%] | +32.6% [+26.1%, +38.4%] | 0.0% [0.0, 3.2] | 94 / 2 / 19 |
| smpo_v2_merged_notes_removed_greedy | 115 (8) | +32.0% [+25.9%, +38.3%] | +32.0% [+25.7%, +38.2%] | 0.9% [0.2, 4.8] | 87 / 15 / 13 |
Paired vs base_greedy (same items; CI resamples buildings):
| Run | Days | Diff mean savings [95% CI] | Diff with unsafe = -100% [95% CI] | Unsafe only in run / only in base | McNemar p |
|---|---|---|---|---|---|
| sft_v7_greedy | 115 | +33.7 pts [+25.8, +41.3] | +29.9 pts [+19.1, +40.0] | 9 / 1 | 0.0215 |
| sft_v8_greedy | 115 | +33.0 pts [+24.2, +41.8] | +29.3 pts [+17.7, +40.2] | 8 / 1 | 0.0391 |
| smpo_v2_merged_greedy | 115 | +31.7 pts [+24.5, +38.0] | +31.7 pts [+24.2, +38.0] | 1 / 1 | 1 |
| final_blend90_greedy | 115 | +31.7 pts [+23.9, +38.3] | +31.7 pts [+23.7, +38.3] | 0 / 1 | 1 |
| grpo_pilot_greedy | 115 | +33.2 pts [+27.4, +37.9] | +33.2 pts [+27.2, +37.9] | 0 / 1 | 1 |
| smpo_v2_merged_notes_removed_greedy | 115 | +32.6 pts [+26.6, +38.6] | +32.6 pts [+26.5, +38.6] | 1 / 1 | 1 |

sft_v7 and sft_v8 were served as base + LoRA adapter; the others as merged weights.

## General skills (general_check.py: GSM8K 300, IFEval 510; reasoning on = think, off = nothink)

| Model | GSM8K think | GSM8K nothink | IFEval think | IFEval nothink |
|---|---|---|---|---|
| Base | 92.7% | 71.7% | 88.4% | 84.7% |
| SFT v7 | 92.7% | 80.7% | 86.3% | 84.3% |
| SMPO v2 merged | 91.0% | 80.7% | 84.9% | 83.5% |
| Final (blend 0.9) | 92.3% | 81.0% | 87.8% | 83.7% |

## Tool calling (tool_check.py: 32 requests, 6 tools; vLLM with tool calling on, Modal L40S, 9 Dec 2026)

| Model | Right tool, think / nothink | With required arguments | No tool when none needed |
|---|---|---|---|
| Base | 24/24 / 23/24 | | |
| Final (blend 0.9) | 24/24 / 23/24 | 24/24 / 23/24 | 8/8 / 8/8 |

File: `tools/final_tool_check.txt`. The base row is from our earlier check; its file is not in this folder.

## Large-model baselines on Baseten (9 Dec 2026): NVIDIA's big Nemotrons, prompted, on the same 193 test days

NVIDIA Nemotron 3.5 Super (120B-A12B) and Nemotron 3 Ultra (550B-A55B) on Baseten Model APIs, given the exact prompt
our model gets, reasoning on, NVIDIA's recommended sampling for reasoning (T 0.6, top_p 0.95), up to 32,768 tokens,
one answer per day. Every plan simulated as for our model (`modal_baseten_baseline.py`: judge_eval.py on a Modal CPU
container, pointed at Baseten's OpenAI-compatible endpoint). All 193 answers valid for both; none cut off.

| Model | Mean savings [95% CI] | Unsafe = -100% [95% CI] | Unsafe [Wilson 95%] | Better / worse / same | Output tokens per answer |
|---|---|---|---|---|---|
| Nemotron 3.5 Super 120B | +14.1% [+7.4, +21.6] | -6.9% [-16.3, +1.7] | 18.1% [13.3, 24.2] | 110 / 47 / 36 | 7,366 |
| Nemotron 3 Ultra 550B | +10.6% [+2.6, +18.1] | -6.7% [-17.9, +2.2] | 17.1% [12.4, 23.0] | 111 / 50 / 32 | 5,729 |
| Our final model (s0) | +26.9% [+20.5, +33.5] | +26.9% [+20.3, +33.7] | 0.0% [0.0, 2.0] | 143 / 26 / 24 | short JSON, no reasoning |
| Base Nano 4B (s0) | -2.7% [-5.6, -0.4] | -3.3% [-6.0, -1.0] | 1.0% [0.3, 3.7] | 3 / 10 / 180 | |

Paired with our final model on the same days (CI resamples buildings):

| Model | Diff in savings [95% CI] | Diff, unsafe = -100% [95% CI] | Unsafe only in this model / only in ours | McNemar p |
|---|---|---|---|---|
| Nemotron 3.5 Super 120B | -12.8 pts [-20.0, -5.0] | -33.8 pts [-41.5, -26.4] | 35 / 0 | 5.8e-11 |
| Nemotron 3 Ultra 550B | -16.3 pts [-25.4, -7.7] | -33.6 pts [-44.4, -24.6] | 33 / 0 | 2.3e-10 |

Files: `baseten_baselines/<model>/` (rows.jsonl without the reasoning text; rows_with_reasoning.jsonl.gz with it;
summary.json) and `baseten_baselines/uncertainty_vs_final.json`. Not tried: prompt engineering for the big models,
greedy decoding for them, or several samples per day.

## Clean-checkout reproduction (9 Dec 2026): three runs per side on the test set

`final_eval/repro/`: `git archive` of the pushed commit, Halo's vLLM image, the manifest's command
(`eval_command.py --model <hub id> --seed <s>`, starting vLLM itself), model pulled from the hub; one L40S
(buildops/modal_repro.py). With seed 0 from the final evaluation above:

| Model | Seed 0 | Seed 1 | Seed 2 | Mean | Unsafe |
|---|---|---|---|---|---|
| Final | +26.90% | +26.45% | +26.45% | **+26.6%** | 0 / 0 / 0 |
| Base | -2.66% | -2.38% | -2.38% | **-2.5%** | 2 / 3 / 3 days |

Final seeds 1 and 2 gave identical plans on all 193 days, as did base seeds 1 and 2; seed 0 differed slightly on most
days. Wall time per run ~10 min (vLLM start-up 1-3 min, generation and simulation ~6-7 min).

## Clean-checkout rerun on H100 (14 Dec 2026): three runs per side, the manifest's headline

`final_eval/h100/`: the same procedure as above (git archive of commit ac2c0f92, Halo's vLLM image, the manifest's
`eval_command.py`, model pulled from the hub), on one H100 per run (buildops/modal_repro.py with REPRO_GPU=H100).

| Model | Seed 0 | Seed 1 | Seed 2 | Mean | Unsafe |
|---|---|---|---|---|---|
| Final | +26.78% | +26.78% | +26.78% | **+26.78%** | 0 / 0 / 0 |
| Base | -2.44% | -2.44% | -2.44% | **-2.44%** | 3 / 3 / 3 days |

On H100 the three runs of each model chose the same plan on all 193 days (only the raw reply text differs on some
days for the final model). Wall time per run 4-8 min, vLLM start-up (2-3 min) and model download included.
