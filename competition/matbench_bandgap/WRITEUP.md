# gpt-oss-20b learns experimental band gaps: Matbench, post-trained with Halo

Team lead: @skr3178 · Track: ft-gpt-oss · Model: [sangramrout/gpt-oss-20b-Halo-BandGap](https://huggingface.co/sangramrout/gpt-oss-20b-Halo-BandGap) · Data: [sangramrout/gpt-oss-20b-Halo-BandGap-data](https://huggingface.co/datasets/sangramrout/gpt-oss-20b-Halo-BandGap-data) · Code: [skr3178/halo, branch ft-gpt-oss-matbench](https://github.com/skr3178/halo/tree/ft-gpt-oss-matbench/competition/matbench_bandgap) · Post: [X](https://x.com/skr3178/status/2131098365740081189)

## 1. What it does, and why

A material's **band gap** decides what it is good for: zero means a metal, around 1-3 eV a semiconductor for solar
cells, LEDs and chips, and above that an insulator. Measuring it takes a sample and a lab. Computing it with density
functional theory (DFT) is cheap but biased: the common PBE method underestimates gaps by roughly 40%.

We post-trained gpt-oss-20b with Halo to give the **measured** band gap of a compound from its formula, and three
related properties: metal or not, whether an alloy forms a metallic glass, and a steel's yield strength. These are
the four formula-only tasks of [Matbench](https://matbench.materialsproject.org/), the standard benchmark for
materials property prediction.

### 1.1 Why an LLM

The evidence for one compound arrives in different forms: computed gaps from several DFT methods, each with its own
bias, and measured values for chemically similar compounds. A language model reads all of it as text, learns how much
to trust each source, and answers in plain words. One model covers all four tasks, and a scientist can simply ask it.

### 1.2 Input and output

Each prompt holds the formula, the computed band gaps that four open databases list for it (Materials Project PBE,
Alexandria SCAN, SNUMAT HSE06, JARVIS TBmBJ, or "none found"), and the measured values of the 10 most similar
training compounds. The answer is one value: a gap in eV, `metal` / `non-metal`, `yes` / `no` for glass, or a yield
strength in MPa. The tuned model answers in 2-4 tokens.

### 1.3 Example (Matbench test set, never trained on)

Boron arsenide, BAs. Measured gap: **1.45 eV**. Computed: 1.52 (PBE), 1.86 (HSE06), 1.71 (TBmBJ).

| Model | Answer |
|---|---|
| Untrained gpt-oss-20b | 0.0 (calls it a metal) |
| Tuned (epoch 1) | **1.50** |

### 1.4 Scoring

| Task | Metric | Better |
|---|---|---|
| Band gap | mean absolute error (eV); an unreadable answer counts as 0 eV | lower |
| Metal or not | ROC AUC from P(metal) of the first answer token (Matbench's metric) | higher |
| Metallic glass | ROC AUC from P(yes) | higher |
| Steel yield strength | mean absolute error (MPa) | lower |

### 1.5 Data

- **Matbench v0.1, split 0**: the training part of all four tasks; the official test part is held out. 10% of the
  band-gap and metal training compounds are kept aside as a validation set.
- **9,113 measured band gaps from the literature** (Dong & Cole 2022, text-mined from papers). 8,662 are training rows.
- **Two held-out literature sets**, never trained on: *Fresh* (139 compounds reported by 3 or more papers that agree
  within 0.3 eV) and *Blind* (451 compounds reported by exactly 2 agreeing papers). Neither is in Matbench.
- **2,268 general replay rows**: the untrained model's own answers to general prompts (math, writing with
  constraints, knowledge), mixed in so the fine-tune keeps its general skills.
- Overlap checks: 0 training compositions in the test, Fresh or Blind sets.

In all: 21,210 training rows (18,942 task + 2,268 replay).

## 2. Results

All numbers: same prompt and template for both models, vLLM in the Halo image, greedy, mean of 3 runs.

### 2.1 Matbench, four formula-only tasks (split 0 test)

| Model | Band gap MAE (eV) ↓ | Metal ROC AUC ↑ | Glass ROC AUC ↑ | Steels MAE (MPa) ↓ |
|---|---|---|---|---|
| Untrained gpt-oss-20b | 0.784 | 0.948 | 0.827 | 115.0 |
| **Tuned (epoch 1)** | **0.262** | **0.993** | **0.939** | 114.9 |
| Change | **−67%** | 86% fewer ranking errors | 65% fewer ranking errors | none (63 steels) |

### 2.2 Compounds outside Matbench

| Set | Untrained | Tuned | Change |
|---|---|---|---|
| Fresh (139 compounds), MAE eV ↓ | 1.757 | 0.468 | −73% |
| Blind (451 compounds), MAE eV ↓ | 1.887 | 0.611 | −68% |

Letting the untrained model reason first helps it (Blind 0.928 eV), and the tuned model still has a third less error
while answering in a few tokens.

### 2.3 General skills and tool use

| Check (reasoning on) | Untrained | Tuned (epoch 1) | Change (95% CI) |
|---|---|---|---|
| GSM8K, 300 problems ↑ | 94.3% | 94.0% | −0.3 (−2.7 to +2.0) |
| IFEval, 510 prompts ↑ | 79.8% | 76.9% | −2.9 (−6.7 to +0.6) |
| Tool choice, 24 cases ↑ | 22/24 | 21/24 | |
| No tool when none needed, 8 cases ↑ | 8/8 | 8/8 | |

No significant drop. Epoch 2 was slightly better on Matbench but lost 9.0 IFEval points (−12.9 to −5.1), so we ship
epoch 1. Our pre-registered rule (lowest validation error) would have picked epoch 2; we overrode it for this reason.

## 3. How we built it

1. **Probe.** Untrained Qwen3.5-9B, Ministral 3 8B and gpt-oss-20b on the two band-gap tasks; gpt-oss-20b was the
   strongest starting point.
2. **SFT with Halo.** LoRA (rank 16) on attention and expert projections, Halo's gpt-oss multiturn template with
   live attention sinks, 2 epochs.
3. **What did not help:** answering metal / non-metal first, adding element-property lines, a band-gap-only model,
   more epochs.
4. **What helped most:** the literature band gaps. They cut the Fresh error from about 1.0 eV to about 0.4 eV.
   Computed-gap hints from four databases helped on Matbench itself.
5. **Final run (v3):** the best data recipe, a 451-compound Blind set held out before training, and general replay.
   1 x H100, 45 minutes, seed 0.

A formula-only version of this model (no computed gaps or literature data, so it is eligible for the Matbench
leaderboard) is submitted to Matbench separately:
[PR #447](https://github.com/materialsproject/matbench/pull/447), 5-fold band-gap MAE 0.324 eV.

## 4. Limits

- Steels has only 63 test steels; no change can be shown there.
- The prompts use computed DFT gaps and literature values, so the scores are not comparable with Matbench's
  formula-only leaderboard.
- Only Matbench split 0 was trained for this model.
- The Fresh set guided our choice of training data, so Blind is the clean held-out number.
- One glass test compound (LaAl4) is also a band-gap / metal training row (a different property). No other test,
  Fresh or Blind composition is in the training rows.

## 5. Reproduce

### 5.1 Evaluate

In Halo's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, the image with vLLM), one GPU, for each model
and seed:

```bash
python3 competition/matbench_bandgap/scripts/eval_command.py --model sangramrout/gpt-oss-20b-Halo-BandGap --seed 0
python3 competition/matbench_bandgap/scripts/eval_command.py --model unsloth/gpt-oss-20b-BF16 --seed 0
```

It serves the model with Halo's gpt-oss multiturn template (or uses `VLLM_SERVER_URL`), runs the six eval sets in
`eval_data/`, and prints one JSON line; the headline is `expt_gap_test_mae`. On one H100 vLLM is ready after about
2 minutes and the six sets take about 25 s per seed, plus the 41.8 GB model download.

### 5.2 Train

```bash
halo launch sft competition/matbench_bandgap/configs/matbench-gptoss-sft-v3.yaml
```

Data: `scripts/build_v2.py --hints all --dc --holdout`, then `scripts/assemble_v3.py`. Rebuilding reproduces the
training file byte for byte; the file itself is in the dataset repo below.

### 5.3 Checkpoints

All on [sangramrout/gpt-oss-20b-Halo-BandGap](https://huggingface.co/sangramrout/gpt-oss-20b-Halo-BandGap), public:

| Where | What |
|---|---|
| `main` | epoch 1 (checkpoint-663), LoRA merged into BF16 weights (9 safetensors shards, 41.8 GB): **the submitted model** |
| branch `epoch2` | epoch 2 (checkpoint-1326), merged the same way |
| `epoch1/`, `epoch2/` | the LoRA adapters as Halo saved them (expert-LoRA, r 16, alpha 32) and the trainer state |
| `chat_template.jinja` | Halo's gpt-oss multiturn template, used in training and evaluation |

Base weights: `unsloth/gpt-oss-20b-BF16` (a BF16 copy of `openai/gpt-oss-20b`). Training data:
[sangramrout/gpt-oss-20b-Halo-BandGap-data](https://huggingface.co/datasets/sangramrout/gpt-oss-20b-Halo-BandGap-data).

## 6. Third-party models and data

| Source | Used for | Licence |
|---|---|---|
| openai/gpt-oss-20b (BF16 copy unsloth/gpt-oss-20b-BF16) | base model | Apache 2.0 |
| Matbench v0.1 (Dunn et al. 2020), from Zhuo et al. 2018 | training rows, test sets | MIT (Matbench) |
| Dong & Cole (2022), text-mined band gaps, figshare 14079863 | training rows, Fresh and Blind sets | data MIT (figshare page); paper CC BY 4.0 |
| Materials Project | computed-gap hints | CC BY 4.0 |
| Alexandria (Schmidt et al.) | computed-gap hints (SCAN) | CC BY 4.0 |
| SNUMAT (Kim et al. 2020) | computed-gap hints (HSE06) | CC BY 4.0 (figshare 35001967) |
| JARVIS-DFT (NIST) | computed-gap hints (TBmBJ) | CC BY 4.0 (figshare 6815699) |
| Replay prompts from our main Halo entry: openai/gpt-oss-120b via Nebius Token Factory, HuggingFaceH4/ultrachat_200k | general replay | Apache 2.0; MIT |
| GSM8K, IFEval | general check only | MIT; Apache 2.0 |

## 7. Platforms used

- **Modal:** the model probe, every earlier training round (one B200 each), their evaluations, the general check and
  the formula-only Matbench model: **$31.93** of credits (Modal billing report).
- **NVIDIA Brev, MassedCompute H100:** the final training run and all of its evaluations: about **$59** of credits
  (15.7 h at $3.76/h, of which about 12 h idle after a monitoring script stopped).
- **Nebius Token Factory:** the replay prompts, shared with our main entry.
