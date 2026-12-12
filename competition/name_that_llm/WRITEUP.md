# Which AI wrote this? Ministral 3 8B learns to tell 18 frontier models apart, post-trained with Halo

Team lead: @skr3178 · Track: ft-mistral

[Model](https://huggingface.co/sangramrout/ministral3-8b-name-that-llm) · [Training data](https://huggingface.co/datasets/sangramrout/name-that-llm-halo-train) · [Code](https://github.com/skr3178/halo/tree/ft-mistral-name-that-llm/competition/name_that_llm) · [Locked test set](https://github.com/skr3178/halo/tree/ft-mistral-name-that-llm/competition/name_that_llm/eval_data) · [Result files](https://huggingface.co/sangramrout/ministral3-8b-name-that-llm/tree/main/final) · [X post](https://x.com/skr3178/status/2131098028174106883)

## Summary

Machine-written text now fills the web and the training sets of the next models. Naming the model that wrote a
passage helps to audit synthetic data and to check which model a vendor really serves. We taught Mistral's
Ministral 3 8B to name which of 18 frontier models wrote a short passage, when all 18 answered the same prompts and
only style is left to go on. After training in Halo with a classifier head and 118,577 extra open-licence texts, it
names the exact author of 61% of texts on a locked test set, where chance is 5.6%, and the right lab for 83%. The
final recipe costs about $8 on one GPU.

**Step by step**

1. **Task:** name which of 18 models wrote a 40–250-word text.
2. **Classifier head:** Halo's classification trainer scores all 18 authors at once.
3. **More data:** 118,577 open-licence texts by the same models, the step that mattered most.
4. **Two stages:** the pool plus the official texts, then two short epochs on the official texts alone.
5. **Result:** 61.1% exact author on a locked test, against 5.6% untrained and 33.1% for TF-IDF.

| Model (540 locked test texts) | Exact author (higher is better) | Right lab (higher is better) |
|---|---:|---:|
| Ministral 3 8B, untrained | 5.6% | 27.8% |
| TF-IDF + logistic regression, same training texts | 33.1% | 68.9% |
| **Ours** | **61.1%** | **82.8%** |

![Exact author on the locked test](charts/ntl_chart2.svg)

*Exact author on the 540 locked test texts; whiskers are Wilson 95% intervals. Orange = no training, aqua = classic baseline, blue = ours.*

![Pipeline: Open Pool and official texts to an 18-way classifier](charts/ntl_chart1.svg)

*The final run on one RTX PRO 6000 (HF Jobs). Stage 1 uses the official texts twice plus the Open Pool. Training runs in Halo 1.3.0.*

**In one line:** the model reads one 40–250-word text, gives a score to each of the 18 possible authors, and is scored on accuracy: the share of 540 locked test texts whose top-scored author is the real one.

## Results

One locked test split: 30 prompts the model never saw × 18 authors = 540 texts, scored once. Brackets show the
Wilson 95% range. **Only it / only ours** counts the texts that one model gets right and the other wrong, and **p**
is the chance of that difference if the two models were equally good.

| Model | Accuracy [95% CI] | Macro-F1 | Only it / only ours right | p |
|---|---:|---:|---:|---:|
| Chance | 5.6% | | | |
| Ministral 3 8B, untrained | 5.6% (30/540) [3.9, 7.8] | 0.013 | 8 / 308 | 3.5e-80 |
| TF-IDF (characters + words) + logistic regression, same training texts | 33.1% (179/540) [29.3, 37.2] | 0.321 | 35 / 186 | 4.6e-26 |
| Ours, stage 1 only | 60.6% (327/540) [56.4, 64.6] | 0.601 | 33 / 36 | 0.81 |
| **Ours, final (the published model)** | **61.1% (330/540) [56.9, 65.1]** | **0.612** | | |

Gain over the untrained model: **+55.6 points** (95% range +50.7 to +60.2 when the 30 test prompts are resampled).
Over TF-IDF: **+28.0 points** (+23.7 to +32.2).

**Conclusion: ours names the exact author 11 times as often as the untrained model and nearly twice as often as
TF-IDF. Most remaining errors are between sibling models from the same lab.**

![Exact author by lab](charts/ntl_chart4.svg)

*Locked test, exact author, grouped by the lab that made the model. The untrained model (0% for five of the six labs) and per-author numbers are in [Miscellaneous](#per-lab-and-per-author).*

General skills are not measured, by design: the score head replaces the language-model output, so the model no
longer writes text and chat benchmarks don't apply.

## Method

### Data

- **Stage 1: 122,895 rows:** 118,577 cleaned Open Pool texts (at most 6,700 per author) plus the 2,159 official
  texts, added twice.
- **Stage 2:** the 2,159 official texts alone.
- **Cleaning:** we dropped every pool text that is close to an official prompt, regenerates one, duplicates an
  official text, or is flagged by the pool's own checks.

### Training

Ministral 3 8B ships as a vision-language checkpoint, so we copy out the language model (309 tensors) and Halo trains
it like any text model. `halo launch classification` with LoRA and an 18-way score head on the last token, on one
RTX PRO 6000 (HF Jobs): stage 1 for one epoch (about 2 h 23 min), a merge, then stage 2 for two epochs (about
5 min). Settings are in [Miscellaneous](#training-settings).

## Validation strategy

- **Dev:** 30 of the 150 official prompts (540 texts). Every choice was made on it.
- **Locked test:** once the recipe was frozen, a fresh 30-prompt split (seed 20261210), with every text's sha256 in
  [`test_lock.json`](https://github.com/skr3178/halo/blob/ft-mistral-name-that-llm/competition/name_that_llm/eval_data/test_lock.json).
  We retrained on the other 120 prompts and scored the test once; the eval command checks every text against the
  lock.
- **No overlap** with the 120,736 training texts: 0 shared prompts, 0 exact or normalised matches, 0 shared runs of
  13 words.
- **Dev tracked test:** 61.9% against 61.1%. Scoring is deterministic: the Hub copy and the local merge give the same
  prediction for all 540 texts.

## Try it

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "sangramrout/ministral3-8b-name-that-llm"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo, dtype=torch.bfloat16, device_map="cuda")
chat = [{"role": "system", "content": "Identify which AI model wrote the following text."},
        {"role": "user", "content": "<the text>"}]
ids = tok(tok.apply_chat_template(chat, tokenize=False), add_special_tokens=False,
          truncation=True, max_length=512, return_tensors="pt").to("cuda")
probs = model(**ids).logits.float().softmax(-1)[0]
print(sorted(zip(probs.tolist(), model.config.id2label.values()), reverse=True)[:3])
```

## Reproduce

Evaluate (Halo image `blackwell-1.3.0`, one GPU, about 4 minutes per model on an RTX PRO 6000 including the download;
no token needed):

```
python3 competition/name_that_llm/scripts/eval_command.py --model sangramrout/ministral3-8b-name-that-llm --seed 0
python3 competition/name_that_llm/scripts/eval_command.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 0
```

Expected: 0.61111 for our model and 0.05556 for the base model. The command writes a JSON report with the range and
every prediction.

Train: the whole final pipeline (baselines, stage 1, merge, stage 2, one test score) runs on HF Jobs from the
published data, about 2.5 h on one RTX PRO 6000. The training files are built by
`competition/name_that_llm/scripts/prep_final.py`.

```
bash competition/name_that_llm/hfjobs/launch_final.sh
```

## Miscellaneous

Click a heading to open it.

<details markdown="1" id="task-details">
<summary><strong>Task details</strong></summary>

**Why it is hard:**
- **Same prompts:** all 18 models answered the same prompts on philosophy, physics, mathematics, biology, computer
  science and creative writing, so the topic gives nothing away.
- **Short texts:** about 40 to 250 words.
- **Siblings:** most labs field several models: OpenAI 5, Anthropic 5, Google 4, ZAI 2, Qwen 1, Moonshot AI 1.

Most detectors only separate human from machine.

**Why this benchmark:** it is the data of the Kaggle Name That LLM competition: 18 current frontier models answering
the same prompts, with a hidden test drawn from prompts absent from training, which our locked split copies.

| | |
|---|---|
| **Input** | One text as the user turn, under a fixed system message, "Identify which AI model wrote the following text." Texts are cut at 512 tokens; the longest test text is 349 |
| **Output** | A score for each of the 18 authors |
| **Scoring** | Accuracy. Kaggle scores the task by balanced accuracy, and every test prompt has one text per author, so on our test set the two are the same number. The untrained model has no score head, so we score each of the 18 names by its log-probability as the reply |

These are our own locked-test numbers, not Kaggle leaderboard scores.

</details>

<details markdown="1" id="each-training-step-on-dev">
<summary><strong>Each training step, on dev (540 texts), with cost</strong></summary>

Every choice was made on the 30-prompt dev split. Costs come from the spend log
([`progress/spend.csv`](https://github.com/skr3178/halo/blob/ft-mistral-name-that-llm/competition/name_that_llm/progress/spend.csv)).

| Step | Dev accuracy (higher is better) | Cost | Kept? |
|---|---:|---:|---|
| Untrained Ministral 3 8B | 5.6% | | start |
| Generative SFT: the model writes the author's name (official texts, 3 epochs) | 41.7% | part of a $4.46 batch | yes |
| Same on Ministral 3 14B | 34.4% | $9.20 for these three, on Brev | no |
| SFT for 5 epochs | 36.3% (overfits) | | no |
| SFT on the Base checkpoint | 38.9% | | no |
| Halo classification trainer, official texts only | 39.3% | about $1.00 | no |
| Classification trainer + 118,577 Open Pool texts, 1 epoch | 59.4% | $6.33 (+ $1.90 for a stopped run) | yes |
| **+ stage 2: two epochs on the official texts only** | **61.9%** | $0.76 | final recipe |

![Each training step on dev](charts/ntl_chart3.svg)

*Whiskers = 95% range from resampling the 30 dev prompts. Blue = kept, gray = dropped, orange = untrained start. Cost under each bar; the three Brev runs shared $9.20.*

![Dev accuracy against time and money spent](progress/progress.png)

**The Open Pool step is the one that mattered: +20 points over the classifier on official texts alone.**

**Stage 2 on the locked test:** 60.6% → 61.1% (+0.6 points, paired 95% range −3.1 to +3.9, McNemar p = 0.81),
against +2.4 on dev. It lifts the weakest authors (glm-5.3-flash +17 points, glm-5.3 +13, gpt-5.6-luna +13) and
costs some others (claude-fable-5 −13, gpt-5.6-terra −20). The recipe was frozen before the test, so we kept it; on
this evidence it is a small, uncertain gain.

</details>

<details markdown="1" id="per-lab-and-per-author">
<summary><strong>Per lab and per author (locked test)</strong></summary>

| Lab | Untrained | TF-IDF | Ours |
|---|---:|---:|---:|
| Qwen | 0% | 33.3% | 83.3% |
| Google | 0% | 44.2% | 69.2% |
| Anthropic | 20.0% | 28.0% | 66.0% |
| OpenAI | 0% | 32.7% | 58.7% |
| Moonshot AI | 0% | 30.0% | 50.0% |
| ZAI | 0% | 26.7% | 33.3% |
| **Right lab, any model** | 27.8% | 68.9% | **82.8%** |

The untrained model scores 20% on Anthropic only because it names claude-opus-4-8 for 513 of the 540 texts.

| Author | Ours | TF-IDF | | Author | Ours | TF-IDF |
|---|---:|---:|---|---|---:|---:|
| claude-opus-5 | 90.0% | 60.0% | | gpt-6-astra | 70.0% | 46.7% |
| gemini-3.1-pro-preview | 86.7% | 86.7% | | gemini-3.8-flash | 60.0% | 23.3% |
| qwen3.8-max | 83.3% | 33.3% | | gpt-5.6-sol | 56.7% | 16.7% |
| gemini-3.6-flash | 80.0% | 33.3% | | gpt-5.6-luna | 53.3% | 43.3% |
| claude-opus-4-6 | 73.3% | 30.0% | | gpt-5.6-terra | 50.0% | 23.3% |
| claude-opus-4-8 | 73.3% | 26.7% | | gemini-3.7-flash | 50.0% | 33.3% |
| claude-sonnet-5 | 63.3% | 23.3% | | kimi-k3 | 50.0% | 30.0% |
| gpt-5.5 | 63.3% | 33.3% | | glm-5.3 | 36.7% | 30.0% |
| | | | | claude-fable-5 | 30.0% | 0.0% |
| | | | | glm-5.3-flash | 30.0% | 23.3% |

Each author has 30 test texts, so one text is 3.3 points. Of the 210 errors:
- gemini-3.7-flash and gemini-3.8-flash are swapped 20 times;
- glm-5.3 and claude-fable-5 are confused 15 times, the one frequent confusion across labs;
- glm-5.3-flash is read as glm-5.3 8 times;
- gpt-5.6-luna is read as gpt-5.6-terra 8 times.

</details>

<details markdown="1" id="acknowledgements">
<summary><strong>Acknowledgements</strong></summary>

Thanks to White Circle and the partner platforms for the competition and the credits. This work builds directly on
the Kaggle community around [Name That LLM](https://www.kaggle.com/competitions/name-that-llm):
- the competition's official texts;
- the [Name That LLM Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) (crtproduction), which collects open-licence texts by the same 18 models;
- the two-stage idea, pool first and then the official texts, from
  [Two-stage LoRA on the public pool](https://www.kaggle.com/code/nishantdahal/two-stage-lora-on-the-public-pool)
  (nishantdahal).

</details>

<details markdown="1" id="what-didn-t-work-and-limits">
<summary><strong>What didn't work, and limits</strong></summary>

| Attempt | Dev | Why we think it failed |
|---|---:|---|
| Ministral 3 14B (generative SFT) | 34.4% vs 41.7% for 8B | the bigger model wasn't the bottleneck; 2,159 texts were |
| 5 epochs of SFT | 36.3% | overfits 120 texts per author |
| SFT from the Base checkpoint | 38.9% | no gain over Instruct |
| Classifier on official texts only | 39.3% | the head alone doesn't help without more data |

- **Closed set:** text by any other model, or by a person, still gets one of the 18 names.
- **One test split** of 30 prompts: the score moves by about ±4 points with the prompt draw. We didn't
  cross-validate.
- **Length:** texts are cut at 512 tokens.
- **Merge rounding:** the published model is the stage-2 adapter merged into bf16 weights. The unmerged adapter
  scored 61.3% (331/540); the merge changes 3 of 540 predictions.
- **Public Kaggle notebooks:** the best single 8B models report about 60–61% on their own cross-validation splits,
  e.g. [this reproducible one](https://www.kaggle.com/code/dhruvtibarewal/name-that-llm-fully-reproducible). The
  splits differ, so this isn't a one-to-one comparison.
- **One lost run:** the first final run lost its stage-1 adapter ($6.75). Halo's checkpoint card had a local path in
  `base_model`, which the Hub rejects. We made upload failures non-fatal and reran it. The test set hadn't been scored,
  so the lock held.

</details>

<details markdown="1" id="training-settings">
<summary><strong>Training settings</strong></summary>

Halo 1.3.0, `halo launch classification`, one RTX PRO 6000 on HF Jobs.

| Parameter | Stage 1 | Stage 2 |
|---|---|---|
| Start from | text-only Ministral 3 8B Instruct | stage 1 merged (LoRA + score head, fp32 merge, saved bf16) |
| Head | 18-way score head on the last token (`SEQ_CLS`) | same |
| LoRA r / α | 16 / 32 | 16 / 32 |
| Target modules | `q,k,v,o_proj`, `gate,up,down_proj` in every layer | same |
| Data | 122,895 rows | 2,159 official texts |
| Epochs | 1 | 2 |
| Learning rate, schedule | 1e-4, cosine, 100 warmup steps | 5e-5, cosine, 20 warmup steps |
| Weight decay | 0.01 | 0.01 |
| Batch size | 32 | 16 |
| Max length | 512 | 512 |
| Wall-clock | about 2 h 23 min | about 5 min |

</details>

<details markdown="1" id="third-party-models-and-data">
<summary><strong>Third-party models and data</strong></summary>

- **Base model:** [`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) (Apache-2.0)
- **Official texts:** Kaggle [Name That LLM](https://www.kaggle.com/competitions/name-that-llm/data) competition data (CC BY-SA 4.0)
- **Open Pool:** [`crtproduction/name-that-llm-open-pool`](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) v20 (CC BY-SA 4.0). Its sources are under CC BY 4.0, CC BY-SA 4.0 or CC0, listed in [`clf_pool_manifest.json`](https://github.com/skr3178/halo/blob/ft-mistral-name-that-llm/competition/name_that_llm/data/clf_pool_manifest.json).
- **Two-stage idea:** [`nishantdahal/two-stage-lora-on-the-public-pool`](https://www.kaggle.com/code/nishantdahal/two-stage-lora-on-the-public-pool)
- **Training and evaluation:** [Halo](https://github.com/whitecircle/halo) 1.3.0, competition branch at 4a6c0a60, image `blackwell-1.3.0` (Apache-2.0)

Our training files are shared under CC BY-SA 4.0, as the sources require; the model is shared under Apache-2.0.

</details>

<details markdown="1" id="platforms-used-and-cost">
<summary><strong>Platforms used and cost</strong></summary>

**Cost:** $39.50 of partner credits, none of our own money. The final recipe alone costs about $8 to run once (the
final run took 153 min and $7.02).

| Platform | What ran there | Cost |
|---|---|---:|
| Modal | Every development run (SFT, classifier and Open Pool runs on one B200 in Halo's image), and scoring on H100 | $16.14 |
| NVIDIA Brev | Three SFT variants on H100: the 14B model, 5 epochs, and the Base checkpoint | $9.20 |
| Hugging Face Jobs | On RTX PRO 6000: a setup test, the final training run on the locked split, the lost run before it ($6.75), the eval-command check | $14.16 |
| **Total** | | **$39.50** |

</details>
