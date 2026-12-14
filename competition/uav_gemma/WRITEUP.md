# Gemma 4 E4B flies drone missions: a small open model as a multi-UAV agent, post-trained with Halo

Team lead: @skr3178 · Track: ft-gemma · Model: [sangramrout/gemma-4-E4B-uav-lora](https://huggingface.co/sangramrout/gemma-4-E4B-uav-lora) · Data: [sangramrout/gemma-4-E4B-uav-data](https://huggingface.co/datasets/sangramrout/uav-gemma-data) · Code: [skr3178/halo, branch ft-gemma-uav](https://github.com/skr3178/halo/tree/ft-gemma-uav/competition/uav_gemma)

**Result, honestly: it did not help.** On 108 held-out missions from the official benchmark, 3 runs each, the base
model passed **18.5%** and ours **16.7%**; on 108 freshly generated missions (1 run), 20.4% vs 14.8%. The tuned model
learned the teachers' long tool loops and timed out on about a third of the missions. We publish it as a negative
result, with all data, code and runs.

## 1. What it does, and why

[MultiUAV-Plat](https://github.com/zhangsheng93/MultiUAV-Plat) is an open simulator and benchmark for teams of drones.
A mission is one sentence of plain English ("Drone 5, drone 4 and drone 3 take off together to 18 m, fly to fixed
targets 1, 3 and 2, ...") on a map with drones, targets, obstacles and weather. An agent completes it by calling the
simulator's 29 tools: `list_drones`, `take_off`, `navigate_to_and_sense`, `take_photo`, `land`, `send_message` and so
on. The simulator then grades the result with the mission's own hidden checks (did drone 3 reach target 2, at which
altitude, did it photograph it, did it land). A mission passes only if every check passes.

The benchmark's reference agent, Agent4Drone, is a LangChain tool agent meant to be driven by a large hosted model.
We wanted a model small enough to run on the drone's ground station: **Gemma 4 E4B** (about 4B effective parameters).
Out of the box it passes few missions: it skips steps, loses track of which drone has which ID, or stops early.

### 1.1 Input and output

The input is the agent's system prompt, the mission sentence, and the 29 tool definitions. The model answers with
tool calls, reads the JSON results, and calls again, 5 to 50 times per mission, until it ends with `[TASK DONE]`. We
changed nothing in the agent, the prompt or the simulator: only the model's weights (a LoRA adapter).

### 1.2 Example (an easy training mission)

> Drone 1 takes off to 13 meters altitude, then rotates to face heading 164 degrees and hovers.

`list_drones` → Drone 1 is `b6f4b785` → `get_weather`, `sense_nearby_entities` → `take_off(b6f4b785, 13.0)` →
`rotate(b6f4b785, 164.0)` → `hover(b6f4b785)` → "[TASK DONE]". The hidden checks then confirm altitude, heading and
hover state.

### 1.3 Scoring

Pass rate: the share of missions whose hidden checks all pass, graded by the simulator itself. We also report the
share of individual checks passed, and tool calls per mission.

## 2. Results

| Eval set (108 missions each) | Base Gemma 4 E4B | Ours (Halo LoRA SFT) |
|---|---:|---:|
| Held-out official missions, run 1 / 2 / 3 | 19 / 20 / 21 passed | 17 / 20 / 17 passed |
| Held-out, mean pass rate | **18.5%** | **16.7%** |
| Held-out, share of checks passed (mean) | 38.4% | 20.7% |
| Missions that hit the time limit (per run) | 0 | 35–40 |
| Fresh missions (new sessions), 1 run | 22 passed (20.4%) | 16 passed (14.8%) |

Every run is in `competition/uav_gemma/results/` (one JSON per run, per-mission rows in `results/per_task/`). All
evaluations ran on one A100 80GB on Hugging Face Jobs in Halo's vLLM image.

Why it got worse: the teacher episodes that pass are long (median 41K tokens), and the student copies their length
without their accuracy. It keeps calling tools (median 10 to 127 calls per mission against 9–10 for the base) until
the mission's time limit ends it. A retry that added operator-note rows to the SFT data passed 6 of 24 pilot
missions, the same as the base, so we did not ship it.

## 3. How we built it

### 3.1 Teacher data, verified by the simulator

We never trained on the benchmark's 75 official sessions. Instead we used the repo's own generators
(`RandomSessionGenerator`, the 3 mission families × 5 difficulty tiers of the official benchmark, the built-in task
templates) to make **105 new sessions** (2,100 missions) with new maps and new template draws.

Three open-weight teachers on **Nebius Token Factory** played Agent4Drone on those missions, through a small logging
proxy that records every request and reply:

1. **DeepSeek-V4.1-Flash** (or MiniMax-M3.1-Flash for one third of the jobs) tried every mission.
2. A different teacher retried only the missions the first one failed.
3. **GLM-5.3-Flash** retried up to 25 of the remaining ones per job.

Only episodes whose mission **passed every hidden check** were kept, the shortest per mission. This "cheapest
teacher first, next teacher only on the failures" ladder solved 377 of 585 missions; the second and third passes
added 63 that the first teacher missed. 345 of the passing episodes ended cleanly (no dangling tool call) and
became training candidates. A 64K-token budget per episode stopped runaway attempts (in the first batch,
75% of the spend came from calls above 32K tokens).

| Batch | Missions | Passed | Nebius cost |
|---|---|---|---|
| batch 1 (pilot sessions) | 99 | 79 | ~$7.3 |
| batch 2a / 2b / 2c (new sessions) | 3 × 162 | 101 / 93 / 104 | $21.95 |
| **total** | **585** | **377** | **~$29** (+ ~$1.5 pilot and probes) |


### 3.2 Training with Halo

LoRA SFT with Halo (`halo launch sft`), r 16, alpha 32, all attention and MLP projections, 2 epochs, learning rate
1e-4 cosine, on one H200 (Hugging Face Jobs, Halo image `blackwell-1.3.1`). Episodes are long (median 41K tokens),
and Halo computes full-vocabulary logits for Gemma 4's multimodal wrapper, so the sequence length is the memory
limit: 64K tokens ran out of memory on both an RTX Pro 6000 (96 GB) and an H200 (141 GB); **48K fits on the H200**.
Episodes longer than 48K tokens are left out.


### 3.3 What did not work

- **Training at 32K tokens** (RTX Pro 6000) kept only half of the passing episodes, mostly the easy ones.
- **A first small run** (45 episodes, 12 steps) made no difference on a 47-mission check (8 vs 8 passed). More data
  was the fix, not more epochs.
- **One pilot mission was never solved** by any teacher, including DeepSeek-V4-Pro: a blind search for a target
  that the photo check then rejects.

## 4. Evaluation design

- **Held-out set:** 108 missions from the official benchmark sessions (never used for training), up to 8 per tier
  and difficulty, at most 4 per task template. Any mission whose wording equals a training mission's wording is
  excluded (5 of the first draw were).
- **Fresh set:** new sessions from the simulator's own generator with a new seed, drawn with the same quotas and the
  same exclusion. Anyone can make more with `--split fresh --seed <n>`.
- **3 seeds** (the seed goes with every request; the agent samples at temperature 0.1), base and tuned model on the
  same missions, same agent, same simulator commit.
- **General check:** GSM8K (300) and IFEval (510 prompts) on the same vLLM server, greedy.
- **Contamination:** 0 exact wording matches between eval and training missions; 5-gram Jaccard of each eval
  mission to its closest training mission: median 0.37, 90th percentile 0.67, max 0.88 (same template, different
  drones, targets and map).

## 5. Limits

- Simulator only; nothing was flown.
- The tuned model is worse than the base on both eval sets (small samples: 108 missions per run).
- 345 training episodes is small; longer episodes (over 48K tokens) were left out, so hard missions are under-represented.
- General skills (GSM8K, IFEval) were not re-measured for the shipped adapter.
- Evaluations ran on an A100, which is not on the competition's GPU list.

## 6. Reproduce

### 6.1 Evaluate

```bash
python3 competition/uav_gemma/code/eval_command.py --model sangramrout/gemma-4-E4B-uav-lora --seed 0
python3 competition/uav_gemma/code/eval_command.py --model google/gemma-4-E4B-it --seed 0          # base
# --split fresh for newly generated missions; --general adds GSM8K + IFEval
```

Run it in Halo's vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1` on one GPU (we used an A100 80GB; an L40S 48 GB also works). It
downloads the simulator at commit `1794e45`, makes two small venvs with uv, starts vLLM (with the LoRA if the model
is an adapter), and runs 8 simulator + agent stacks in parallel. Results: `/tmp/uav_eval/<name>/eval_summary.json`.

### 6.2 Data and training

- Sessions: `code/gen_sessions.py`. Teacher runs: `code/hfjob_uav.py` with `code/cfg_batch*.json` (HF Jobs CPU, Nebius
  key needed). Rows: `code/build_sft.py` (passing episodes, shortest per mission).
- Training: `code/hfjob_sft.py` with `code/cfg_sft_full.json` (HF Jobs H200), which writes
  `configs/uav-gemma4-e4b-sft.yaml` and runs `halo launch sft` on it.

## 7. Third-party models and data

| Source | Used for | Licence |
|---|---|---|
| google/gemma-4-E4B-it | base model | Apache 2.0 (the adapter is released under Apache 2.0) |
| MultiUAV-Plat (simulator, Agent4Drone, benchmark, generators), commit 1794e45 | environment, eval missions | GPL-3.0 (downloaded at run time, not copied) |
| DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, GLM-5.3-Flash via Nebius Token Factory | teacher episodes | DeepSeek-V4.1-Flash MIT; GLM-5.3-Flash MIT; MiniMax-M3.1-Flash MiniMax Community License ("Built with MiniMax M3.1-Flash"); outputs used under the Nebius Token Factory terms, unaltered |
| GSM8K, IFEval | general check only | MIT; Apache 2.0 |

## 8. Platforms used

- **Nebius Token Factory:** all teacher episodes (DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, GLM-5.3-Flash; a
  DeepSeek-V4-Pro probe): about **$31** of credits, most prompt tokens served from the prefix cache.
- **Hugging Face Jobs:** the simulator runs for data generation (CPU), every training run (RTX Pro 6000, H200) and
  every evaluation (A100 80GB for the final runs, Halo's vLLM image), paid with Halo credits.
- **Hugging Face Hub:** model, dataset and this writeup.
