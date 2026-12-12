# gpt-oss-20b learns experimental band gaps: Matbench, post-trained with Halo

Team lead: @skr3178 · Track: ft-gpt-oss

[Model](https://huggingface.co/sangramrout/gpt-oss-20b-Halo-BandGap) · [Training data and eval sets](https://huggingface.co/datasets/sangramrout/gpt-oss-20b-Halo-BandGap-data) · [Code](https://github.com/skr3178/halo/tree/ft-gpt-oss-matbench/competition/matbench_bandgap) · [Result files](https://github.com/skr3178/halo/tree/ft-gpt-oss-matbench/competition/matbench_bandgap/results) · [X post](https://x.com/skr3178/status/2131098365740081189)

## Summary

A material's band gap decides whether it can become a solar cell, an LED or a chip. Measuring one takes a sample and
a lab, and the cheap computed estimates are biased: the common PBE method underestimates gaps by roughly 40%. We
taught OpenAI's gpt-oss-20b to give the *measured* band gap from a chemical formula, by showing it the evidence a
scientist would use: computed gaps from four open databases and the measured gaps of the 10 most similar known
compounds. After training in Halo, its error on the Matbench test set falls by two thirds, and by about the same on
451 literature compounds held out before training. The same model also answers three related Matbench tasks.

**Step by step**

1. **Task:** from a formula, give the measured band gap (plus metal or not, metallic glass, steel strength).
2. **Evidence in the prompt:** four computed gaps and the 10 most similar measured compounds.
3. **More data:** 8,662 measured band gaps from the literature, the step that mattered most.
4. **SFT in Halo:** LoRA, with general replay to keep other skills.
5. **Result:** band-gap error down 67%; we ship epoch 1 because epoch 2 lost 9 IFEval points.

| Task (Matbench test unless noted) | Untrained | Ours | Change (relative) |
|---|---:|---:|---:|
| Band gap error, eV (lower is better) | 0.784 | **0.262** | −0.522 eV (**−67%**) |
| Metal or not, ROC AUC (higher is better) | 0.948 | **0.993** | +0.045 (**+4.7%**) |
| Metallic glass, ROC AUC (higher is better) | 0.827 | **0.939** | +0.112 (**+13.5%**) |
| Band gap error on 451 held-out literature compounds, eV (lower is better) | 1.887 | **0.611** | −1.276 eV (**−68%**) |

![Untrained against ours, both metrics](charts/matbench_chart2.svg)

*Left: band-gap error in eV, shorter is better. Right: ROC AUC on the two yes/no tasks, taller is better; its axis starts at 0.5, which is guessing. Mean of 3 runs; black lines are 95% ranges.*

![Pipeline: evidence in the prompt to a band-gap model](charts/matbench_chart1.svg)

*The model sees the evidence a scientist would use and learns how far to trust each source. Training runs in Halo 1.3.0.*

**In one line:** the model reads a chemical formula, four computed band gaps and the measured values of the 10 most similar training compounds, answers with one value (a gap in eV, metal or non-metal, glass yes or no, or a steel's strength in MPa), and is scored with Matbench's metrics: mean absolute error for numbers, ROC AUC for yes/no answers.

## Results

Matbench split 0 test, plus two sets of literature compounds outside Matbench. Both models get the same prompts;
each value is the mean of 3 greedy runs. Brackets show the 95% range. **Better / worse** counts the items where ours
is closer to the truth (or the only one right) against those where the untrained model is, and **p** is the chance of
a change this large if training had done nothing.

| Set (test items) | Metric | Untrained | Ours | Change [95% CI] | Better / worse | p |
|---|---|---:|---:|---|---:|---:|
| Band gap (921) | error, eV (lower is better) | 0.784 | 0.262 | **−0.522** [−0.591, −0.453] | 321 / 44 | < 0.0001 |
| Metal or not (985) | ROC AUC (higher is better) | 0.948 | 0.993 | **+0.045** [+0.034, +0.056] | 143 / 19 | < 0.0001 |
| Metallic glass (1,136) | ROC AUC (higher is better) | 0.827 | 0.939 | **+0.112** [+0.090, +0.136] | 564 / 73 | < 0.0001 |
| Steel yield strength (63) | error, MPa (lower is better) | 115.0 | 114.9 | −0.1 [−29.0, +28.1] | | 0.99 |
| Blind literature set (451, held out before training) | error, eV (lower is better) | 1.887 | 0.611 | **−1.276** [−1.401, −1.154] | 348 / 39 | < 0.0001 |
| Fresh literature set (139, guided our data choice) | error, eV (lower is better) | 1.757 | 0.468 | **−1.289** [−1.495, −1.092] | 110 / 11 | < 0.0001 |

**Conclusion: training cut the band-gap error by two thirds, on Matbench and on literature compounds the model never
saw, and improved both yes/no tasks. Steels has too few test items to show a change either way.**

Against the untrained model allowed to reason before it answers (reasoning-first rows are one run):

| Set (error, eV, lower is better) | Untrained | Untrained, reasoning first | Ours |
|---|---:|---:|---:|
| Matbench test (921) | 0.784 | 0.477 | **0.262** |
| Fresh (139) | 1.757 | 0.832 | **0.468** |
| Blind (451) | 1.887 | 0.928 | **0.611** |

**Reasoning first cuts the untrained model's error by 39–53%; ours still has a third to a half less error, answering
in a few tokens.**

![Against the untrained model reasoning first](charts/matbench_chart3.svg)

*Band-gap error in eV, shorter is better. Untrained and ours are means of 3 runs; reasoning first is one run.*

### General skills and tool use

Two standard checks and one of our own show what training cost elsewhere:

- **GSM8K:** grade-school math word problems; the score is the share answered correctly (300 problems).
- **IFEval:** prompts with rules a program can check, such as "under 100 words" or "exactly 3 bullet points"; the
  score is the share of prompts where every rule is obeyed (510 prompts).
- **Right tool:** our own check that the model still picks the correct tool (24 cases), and calls none when none is
  needed (8 cases).

All with reasoning on.

| Check (higher is better) | Untrained → epoch 1 (shipped) | Change | Epoch 2 change |
|---|---|---:|---:|
| GSM8K | 94.3% → 94.0% | −0.3 | −1.7 |
| IFEval | 79.8% → 76.9% | −2.9 | **−9.0** |
| Right tool / no tool when none needed | 22 / 8 → 21 / 8 | −1 / 0 | −1 / 0 |

**Conclusion: epoch 1 shows no significant loss on any check (IFEval −2.9, 95% range −6.7 to +0.6). Our rule
(lowest validation error) picked epoch 2, which is 0.01 eV better on the test set but loses 9.0 IFEval points
(range −12.9 to −5.1). We ship epoch 1 and publish epoch 2 on a branch.**

## Method

### Base model

gpt-oss-20b. In an untrained probe (formula plus the 10 most similar training compounds, low reasoning) it tied
Qwen3.5-9B on band gap (0.447 against 0.451 eV; Ministral 3 8B 0.491) and was clearly ahead on metal or not
(balanced accuracy 0.873 against 0.809 and 0.724).

### Training data

- **21,210 rows:**
  - 10,280 Matbench rows from fold-0 train, across the four tasks;
  - 8,662 measured band gaps from Dong & Cole (2022), in no Matbench task (the other 451 of their 9,113 are the
    Blind test set);
  - 2,268 general replay rows: math, writing with constraints and knowledge prompts, answered by the untrained model.
- Every task prompt carries the four computed gaps (or "none found") and the 10 most similar training compounds.

### Training

SFT with LoRA in Halo 1.3.0 (`halo launch sft`), 2 epochs on one H100, about 45 minutes; we ship epoch 1. Settings
are in [Miscellaneous](#training-settings).

## Validation strategy

- **Checkpoints were chosen on Matbench validation** (10% of fold-0 train). The headline numbers are the fold-0 test
  set.
- **Two literature sets outside Matbench:** Fresh (139 compounds reported by ≥3 papers that agree within 0.3 eV)
  guided our data choice, so it isn't clean. Blind (451 compounds reported by exactly 2 agreeing papers) was set aside
  before the final run and scored once.
- **No overlap:** no training composition is in its own task's test set, and neighbour lists use training rows only.
  One glass test compound (LaAl4) is also a band-gap / metal training row, a different property.
- **CIs** are a bootstrap over compounds (10,000 resamples). p comes from a paired sign-flip permutation test for
  errors and an exact McNemar test for metal and glass (majority answer of the 3 runs).

## Reproduce

Evaluate (Halo's image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, one GPU). vLLM is ready in about
2 minutes on an H100, plus the 41.8 GB download; the six eval sets take about 25 s per seed:

```bash
python3 competition/matbench_bandgap/scripts/eval_command.py --model sangramrout/gpt-oss-20b-Halo-BandGap --seed 0
python3 competition/matbench_bandgap/scripts/eval_command.py --model unsloth/gpt-oss-20b-BF16 --seed 0
```

The command prints one JSON line; the headline is `expt_gap_test_mae`.

Train: build the data with `scripts/build_v2.py --hints all --dc --holdout`, then `scripts/assemble_v3.py` (the
rebuild reproduces the training file byte for byte), then:

```bash
halo launch sft competition/matbench_bandgap/configs/matbench-gptoss-sft-v3.yaml
```

## Miscellaneous

Click a heading to open it.

<details markdown="1" id="task-details">
<summary><strong>Task details</strong></summary>

**Why band gaps.** A material's band gap decides what it is good for:
- zero: a metal;
- about 1–3 eV: a semiconductor for solar cells, LEDs and chips;
- higher: an insulator.

**Why Matbench.** It is the standard benchmark for machine learning on materials, with fixed splits and metrics, and
its measured band gaps are exactly the property that cheap computed estimates get wrong.

**Why an LLM.** The evidence for one compound arrives in different forms: computed gaps from several DFT methods,
each with its own bias, and measured values for similar compounds. A language model reads all of it as text, learns
how much to trust each source, and answers in plain words. One model covers all four tasks.

| | |
|---|---|
| **Input** | The formula; the computed gaps that four open databases list for it (Materials Project PBE, Alexandria SCAN, SNUMAT HSE06, JARVIS TBmBJ), or "none found"; the measured values of the 10 most similar training compounds |
| **Output** | One value: a gap in eV, `metal` / `non-metal`, `yes` / `no`, or MPa |
| **Scoring** | Matbench's: mean absolute error for band gap and steels (an unreadable gap answer counts as 0 eV); ROC AUC for metal and glass, from the probability of the first answer token |
| **Example** (Matbench test, never trained on) | Boron arsenide, BAs. Measured 1.45 eV; computed 1.52 (PBE), 1.86 (HSE06), 1.71 (TBmBJ). The untrained model answers 0.0, calling it a metal. Ours answers **1.50** |

Our numbers are not comparable with the Matbench leaderboard, which is formula-only. A formula-only version is
submitted to Matbench separately: [PR #447](https://github.com/materialsproject/matbench/pull/447), 5-fold band-gap
error 0.324 eV.

</details>

<details markdown="1" id="each-training-step-on-split-0">
<summary><strong>Each training step, on split 0</strong></summary>

Band-gap error in eV, lower is better. Untrained and v3 are means of 3 runs, the others one run.

| Run | What changed | Val | Test | Fresh |
|---|---|---:|---:|---:|
| Untrained | — | 0.909 | 0.784 | 1.757 |
| No hints (the formula-only model, Matbench PR #447), epoch 2 | formula + neighbours only | 0.300 | 0.327 | 1.210 |
| F1 | answer metal / non-metal first | 0.317 | 0.321 | 1.287 |
| F2 | + element-property line | 0.353 | 0.340 | 1.276 |
| F3 | band-gap-only model | 0.335 | 0.315 | 1.403 |
| v2a, epoch 2 | + four computed-gap hints | 0.244 | 0.250 | 1.046 |
| **v2b, epoch 2** | v2a + 9,113 literature band gaps | 0.267 | 0.265 | **0.390** |
| v2c, epoch 3 | v2b + metal-first | 0.314 | 0.291 | 0.440 |
| **v3, epoch 1 (shipped)** | v2b + Blind held out + general replay | 0.308 | 0.262 | 0.468 |
| v3, epoch 2 | same run, one more epoch | 0.285 | 0.252 | 0.463 |

![Each training step](charts/matbench_chart4.svg)

*One run each except untrained and v3 (means of 3). Blue = kept in the recipe, grey = not kept. The literature data (v2b) is the step that matters.*

**The computed-gap hints help on Matbench itself; the literature data is what moves the Fresh error, from about
1.0–1.3 eV to about 0.4 eV. Nothing else beat its parent.**

</details>

<details markdown="1" id="acknowledgements">
<summary><strong>Acknowledgements</strong></summary>

Thanks to White Circle and the partner platforms for the competition and the credits.
- **Matbench** (Dunn et al. 2020) provides the tasks, splits and metrics.
- **Dong & Cole (2022)** text-mined the 9,113 measured band gaps that turned out to be our biggest lever.
- **Materials Project, Alexandria, SNUMAT and JARVIS-DFT** publish the computed gaps we use as hints.

</details>

<details markdown="1" id="what-didn-t-work-and-limits">
<summary><strong>What didn't work, and limits</strong></summary>

| Attempt | Result |
|---|---|
| Answer metal / non-metal first (F1, v2c) | Worse on Fresh than its parent |
| Element-property line (F2) | Worse on validation and Fresh |
| Band-gap-only model (F3) | Worse on Fresh: the other tasks help |
| A second epoch | 0.01 eV better on test, 9 IFEval points worse |

- **Steels** has only 63 test steels, too few to show any change.
- **Only Matbench split 0** was trained for this model.
- **Fresh guided our data choice,** so Blind is the clean held-out number.

</details>

<details markdown="1" id="training-settings">
<summary><strong>Training settings</strong></summary>

| Parameter | Value |
|---|---|
| Base | `unsloth/gpt-oss-20b-BF16` (BF16 copy of `openai/gpt-oss-20b`) |
| Method | `halo launch sft`, LoRA on attention and expert projections, expert LoRA merged on save |
| LoRA r / α | 16 / 32 |
| Target modules | `q,k,v,o_proj`, `gate_up_proj`, `down_proj` |
| Chat template | Halo's gpt-oss multiturn template, live attention sinks (`reset_sinks: false`) |
| Attention | flex attention |
| Router aux loss | 0.001 |
| Epochs | 2 (we ship epoch 1) |
| Learning rate, schedule | 1e-4, cosine, 20 warmup steps |
| Batch | 8 × 4 gradient accumulation = 32 |
| Max length | 1,024, no packing |
| Hardware, time | 1 × H100, about 45 min for both epochs |

On the model repo: `main` is epoch 1 (checkpoint-663) merged into BF16 weights, 41.8 GB, **the submitted model**;
branch `epoch2` is epoch 2 merged the same way; `epoch1/` and `epoch2/` hold the LoRA adapters and trainer state.

</details>

<details markdown="1" id="third-party-models-and-data">
<summary><strong>Third-party models and data</strong></summary>

| Source | Used for | Licence |
|---|---|---|
| `openai/gpt-oss-20b` (BF16 copy `unsloth/gpt-oss-20b-BF16`) | base model | Apache 2.0 |
| Matbench v0.1 (Dunn et al. 2020), from Zhuo et al. 2018 | training rows, test sets | MIT |
| Dong & Cole (2022), figshare 14079863 | training rows, Fresh, Blind | data MIT (figshare page); paper CC BY 4.0 |
| Materials Project | computed-gap hints | CC BY 4.0 |
| Alexandria (Schmidt et al.) | computed-gap hints (SCAN) | CC BY 4.0 |
| SNUMAT (Kim et al. 2020), figshare 35001967 | computed-gap hints (HSE06) | CC BY 4.0 |
| JARVIS-DFT (NIST), figshare 6815699 | computed-gap hints (TBmBJ) | CC BY 4.0 |
| Replay prompts: `openai/gpt-oss-120b` via Nebius Token Factory, `HuggingFaceH4/ultrachat_200k` | general replay | Apache 2.0; MIT |
| GSM8K, IFEval | general check only | MIT; Apache 2.0 |

</details>

<details markdown="1" id="platforms-used-and-cost">
<summary><strong>Platforms used and cost</strong></summary>

**Cost:** about $91 of partner credits, none of our own money.

| Platform | What ran there | Cost |
|---|---|---:|
| Modal | The base-model probe; every earlier training round on one B200 each, and their evaluations; the general check; the formula-only Matbench model | $31.93 |
| NVIDIA Brev (MassedCompute H100) | The final training run and all its evaluations: 15.7 h billed at $3.76/h, about 12 h of it idle after a monitoring script stopped | ~$59 |
| Nebius Token Factory | gpt-oss-120b wrote the general replay prompts (spent under our building-ops entry, about $0.23); this entry reuses them | $0 new |
| **Total** | | **~$91** |

</details>
