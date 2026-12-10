# Matbench band gap (Halo ft-gpt-oss): final results, 10 Dec 2026

Model: gpt-oss-20b + LoRA. Numbers are 3-run means unless marked (1 run). Raw: runs/sft_eval/scores.json, runs/brev_v3/.
v3 tag mapping: v3e2 = checkpoint-663 = epoch 1; v3e1 = checkpoint-1326 = epoch 2 (runs/brev_v3/TAG_NOTE.md).

## Metrics
| Metric | What it measures | Better |
|---|---|---|
| Band-gap MAE (eV) | mean absolute error of the predicted band gap; unparseable answer counted as 0 eV | lower |
| Metal bAcc | balanced accuracy, metal vs non-metal | higher (max 1) |
| Metal ROC AUC | ranking quality from P(metal); Matbench's official metric for this task | higher (max 1) |
| GSM8K / IFEval accuracy | general math / instruction following (general check) | higher |
| Tool check | right tool chosen, out of 24; no tool when none needed, out of 8 | higher |

Eval sets: Matbench val (289 gap / 320 metal) and test (921 / 985) on split 0; Fresh = 139 compounds pre-registered
8 Dec (used during development, so seen by model selection); Blind = 451 compounds, scored once, first time 10 Dec.

## A. Headline: base vs public model vs final
| Model | Val gap MAE | Test gap MAE | Fresh MAE | Blind MAE | Test metal bAcc | Test metal AUC |
|---|---|---|---|---|---|---|
| Untrained, formula-only prompt | - | - | 1.552 | 1.866 | - | - |
| Untrained, v3 prompt | 0.909 | 0.784 | 1.757 | 1.887 | 0.832 | 0.948 |
| Untrained, v3 prompt + reasoning (1 run) | - | 0.477 | 0.832 | 0.928 | - | - |
| Public Matbench model (formula-only, ckpt-644) | 0.300 | 0.328 | 1.210 | 1.348 | 0.926 | 0.973 |
| **v3 epoch 1** (ckpt-663) | 0.308 | 0.262 | 0.468 | 0.611 | 0.958 | 0.993 |
| v3 epoch 1 + reasoning (1 run) | - | 0.273 | 0.448 | 0.606 | - | - |
| **v3 epoch 2** (ckpt-1326) | **0.285** | **0.252** | 0.463 | **0.572** | **0.960** | 0.992 |
| v3 epoch 2 + reasoning (1 run) | - | 0.278 | **0.438** | 0.582 | - | - |

## B. General check (higher is better; change vs untrained, paired bootstrap 95% CI)
| Model | GSM8K think | IFEval think | GSM8K no-think | IFEval no-think | Tools (think / no-think) |
|---|---|---|---|---|---|
| Untrained | 94.3% | 79.8% | 92.0% | 73.5% | 22/24, 8/8 / 22/24, 8/8 |
| v3 epoch 1 | 94.0% (-0.3, CI -2.7..+2.0) | 76.9% (-2.9, CI -6.7..+0.6) | 90.0% (-2.0, CI -4.7..+1.0) | 70.8% (-2.7, CI -6.5..+1.0) | 21/24, 8/8 / 22/24, 8/8 |
| v3 epoch 2 | 92.7% (-1.7, CI -3.7..+0.3) | **70.8% (-9.0, CI -12.9..-5.1)** | **89.0% (-3.0, CI -6.0..-0.3)** | **67.1% (-6.5, CI -10.2..-2.7)** | 21/24, 8/8 / 23/24, 8/8 |
Bold = significant drop. Halo: "a clear drop costs points; a large drop disqualifies" (no number given).

## C. Every checkpoint tested on 9-10 Dec (split 0; 1 run each)
| Tag | What it is | Val gap | Test gap | Fresh | Val metal bAcc | Test metal bAcc | Test metal AUC |
|---|---|---|---|---|---|---|---|
| base_mt_f0 | untrained, direct answer | - | 0.566 | - | - | 0.829 | 0.940 |
| base_reason_f0 | untrained, reasons first | - | 0.495 | - | - | 0.883 | - |
| nohint e1 | formula-only, epoch 1 | 0.418 | 0.329 | - | 0.925 | 0.914 | - |
| nohint e2 (= public model) | formula-only, epoch 2 | 0.300 | 0.327 | - | 0.934 | 0.927 | 0.973 |
| F1 e1/e2/e3 | + metal-first answers, 3 ep | 0.337/0.317/0.324 | 0.337/0.321/0.340 | 1.276/1.287/1.113 | 0.915 | 0.916-0.918 | 0.965-0.975 |
| F2 e1/e2 | + element-property line | 0.366/0.353 | 0.349/0.340 | 1.381/1.276 | 0.908/0.922 | 0.912/0.926 | 0.973/0.969 |
| F3 e1/e2 | gap-only model | 0.413/0.335 | 0.390/0.315 | 1.670/1.403 | - | - | - |
| base folds 1-4 | public recipe on Matbench folds 1-4 (own val/test) | 0.317-0.432 | 0.302-0.348 | - | 0.921-0.933 | 0.911-0.919 | 0.972-0.976 |
| v1 e1/e2 | + hints, epoch 1/2 | 0.322/0.266 | 0.250/0.236 | 1.030 (e2) | 0.948/0.962 | 0.962/0.957 | - |
| v2a e1/e2 | + 4 computed-gap hints | 0.317/0.244 | 0.251/0.250 | 1.148/1.046 | 0.952/0.953 | 0.958/0.954 | - |
| v2b e1/e2 | v2a + 9,113 literature gaps | 0.292/0.267 | 0.270/0.265 | 0.417/0.390 | 0.965/0.959 | 0.957/0.956 | - |
| v2c e1/e2/e3 | v2b + metal-first, 3 ep | 0.362/0.323/0.314 | 0.340/0.297/0.291 | 0.381/0.379/0.440 | 0.957-0.968 | 0.944-0.958 | - |
| v3 e1 / e2 | v2b data + held-out literature pool + general replay (final) | 0.308/0.285 | 0.262/0.252 | 0.468/0.463 | 0.957/0.963 | 0.958/0.960 | 0.993/0.992 |

Notes: v1/v2/v3 use extra data (computed-gap hints, literature), so they are not comparable with Matbench's formula-only
leaderboard; the formula-only public model is the Matbench entry (PR #447, 5-fold MAE 0.324, AUC 0.974).
Fresh was used to choose v2b, so Blind is the clean held-out number.

## D. Matbench metrics only, every checkpoint (split 0; v3 and untrained-v3 rows are 3-run means)
| Checkpoint | Gap MAE val (eV, lower) | Gap MAE test (eV, lower) | Metal ROC AUC test (higher) | Metal bAcc test (higher) |
|---|---|---|---|---|
| Untrained, direct answer | - | 0.566 | 0.940 | 0.829 |
| Untrained, reasons first | - | 0.495 | - | 0.883 |
| Untrained, v3 prompt | 0.909 | 0.784 | 0.948 | 0.832 |
| Untrained, v3 prompt + reasoning | - | 0.477 | - | - |
| No-hint e1 | 0.418 | 0.329 | - | 0.914 |
| No-hint e2 = public model | 0.300 | 0.328 | 0.973 | 0.927 |
| F1 e1 / e2 / e3 | 0.337 / 0.317 / 0.324 | 0.337 / 0.321 / 0.340 | 0.975 / 0.967 / 0.965 | 0.916 / 0.918 / 0.915 |
| F2 e1 / e2 | 0.366 / 0.353 | 0.349 / 0.340 | 0.973 / 0.969 | 0.911 / 0.926 |
| F3 e1 / e2 | 0.413 / 0.335 | 0.390 / 0.315 | - | - |
| v1 e1 / e2 | 0.322 / 0.266 | 0.250 / 0.236 | - | 0.962 / 0.957 |
| v2a e1 / e2 | 0.317 / 0.244 | 0.251 / 0.250 | - | 0.958 / 0.954 |
| v2b e1 / e2 | 0.292 / 0.267 | 0.270 / 0.265 | - | 0.957 / 0.956 |
| v2c e1 / e2 / e3 | 0.362 / 0.323 / 0.314 | 0.340 / 0.297 / 0.291 | - | 0.958 / 0.951 / 0.944 |
| v3 e1 (ckpt-663) | 0.308 | 0.262 | 0.993 | 0.958 |
| v3 e2 (ckpt-1326) | 0.285 | 0.252 | 0.992 | 0.960 |
Official Matbench 5-fold score of the public model (PR #447): gap MAE 0.324, metal ROC AUC 0.974.
AUC "-" = run did not record P(metal).

## E. All four Matbench formula-only tasks, same v3 prompt for every model (split 0 test; 3-run means), scored 10 Dec 14:35 IST
Glass/steels prompts: sft_v3x/ (build_v2.py --extra_tests; the rebuild reproduced every existing v3 file byte for byte).
Raw: runs/brev_v3/extra/. Eval on mb-mc 14:22-14:29 IST.
| Model | Band gap MAE eV (lower) | Metal ROC AUC (higher) | Glass ROC AUC (higher) | Steels MAE MPa (lower) |
|---|---|---|---|---|
| Untrained gpt-oss-20b | 0.784 | 0.948 | 0.827 | 115.0 |
| v3 epoch 1 | 0.262 (-67%) | 0.993 (86% fewer ranking errors) | 0.939 (65% fewer) | 114.9 (0%; CI -29.6..+27.0) |
| v3 epoch 2 | 0.252 (-68%) | 0.992 (85% fewer) | 0.942 (67% fewer) | 108.3 (-6%; CI -34.1..+20.1, n.s.) |
Glass balanced accuracy: untrained 0.600, epoch 1 0.837, epoch 2 0.845. Steels has only 63 test steels: no significant change.
Public formula-only model on its own prompt (split 0): 0.328 / 0.973 / 0.941 / 101.6 vs untrained on that prompt 0.566 / 0.940 / 0.841 / 117.6.
