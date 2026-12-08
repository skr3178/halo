# Pre-registered evaluation sets (fixed 8 Dec 2026, before the final model is chosen)

Two new evaluation sets, generated and hashed before any model was run on them. The commit that adds this file is
the timestamp. **No model, including the base model, has been run on these files.** The default plan has not been
simulated on them either: `judge_eval.py` simulates each day's default plan itself, because these items carry no
default result.

## The sets

| Set | Folder | Items | Plain / with an operator note | Note items in held-out phrasing | Buildings | Weather |
|---|---|---|---|---|---|---|
| Fresh (in distribution) | `fresh/` | 149 | 100 / 49 | 27 | 20 (4 per station) | Atlanta, Denver, Fairbanks, Phoenix, Singapore |
| Shifted (unseen climate) | `shift/` | 58 | 36 / 22 | 16 | 9 | Minneapolis only |

- **Fresh:** new buildings from the same sampler as training, on the five training weather stations. It answers
  "does the gain hold on buildings and days nobody has seen?"
- **Shifted:** new buildings at Minneapolis, a station no training, dev or test item uses: cold continental winters
  and humid summers. The generator supports this shift cleanly (`--stations`), whereas building parameters outside the
  training ranges would need a change to the sampler. It answers "does the gain hold in a climate the model has
  never seen?"
- **Days:** day of year divisible by 4, which training never uses. Building seeds come from a range no split uses
  (1,000,000 + seed × 100,000; train 100k+, dev 200k+, test 300k+, fresh 400k+). No item id overlaps an existing
  train, dev, test or fresh item.

## How they were made

Generator: `buildops/make_fresh_items.py` (code as committed with this file), run with the starter kit's environment.

```
# Fresh: one seed per training station, 4 buildings x 5 days each
make_fresh_items.py --seed 821 --buildings 4 --dates 5 --stations atlanta   --out parts/atlanta
make_fresh_items.py --seed 822 --buildings 4 --dates 5 --stations denver    --out parts/denver
make_fresh_items.py --seed 823 --buildings 4 --dates 5 --stations fairbanks --out parts/fairbanks
make_fresh_items.py --seed 824 --buildings 4 --dates 5 --stations phoenix   --out parts/phoenix
make_fresh_items.py --seed 825 --buildings 4 --dates 5 --stations singapore --out parts/singapore
# fresh/items.jsonl = the five items.jsonl concatenated in that order; fresh/buildings = the five buildings folders

# Shifted
make_fresh_items.py --seed 813 --buildings 9 --dates 4 --stations minneapolis --out shift
```

- The generator is deterministic: regenerating seeds 821 and 813 gave byte-identical items and building files.
- Default `--notes-share 0.5`: about half the days get an operator-note twin, and half of those use the held-out
  phrasings.
- Disclosure: a first draft used a single seed (812, 17 buildings, all five stations at random) and came out
  unbalanced: 49 Denver items, 5 Singapore. Singapore is a known weak spot in the 30-day Kaggle check, so a set with
  little Singapore would flatter us. That draft was discarded before any model or default-plan run, and replaced by
  one seed per station.

## Hashes (SHA-256)

- `fresh/items.jsonl`: `2263b6bd051fa7b7d20ac50acc01bb7d2497af2817fca250806f5ec526ef0987`
- `shift/items.jsonl`: `415df8180756d94979732e887240de13a1ab9873f0d5414c113c328e45319165`
- `SHA256SUMS` (every file in this folder, building specs included): `f4333c917827edff12254c675769c64dafe1b7c21192557e581c352210eb6f71`

Check: `cd buildops/eval_data_prereg && sha256sum -c SHA256SUMS`.

## Evaluation protocol (fixed now)

1. **Models:** the base model (`nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, rev dfaf35de) and the final model, each with
   the identical command. Any other model run on these sets is reported too; nothing is dropped.
2. **Command:**
   ```
   python3 competition/buildops/eval_command.py --model <model> --seed <s> \
       --data competition/buildops/eval_data_prereg/<fresh|shift> --out <dir>
   ```
   Extra flags are passed through to `judge_eval.py`. Settings: reasoning off, one request at a time, prefix caching
   off, merged weights, `max_tokens 1024`, `top_p 0.95`.
3. **Sampling:** the final model's shipped setting, decided on dev before these sets are run. Greedy
   (`--temperature 0`) if the final model is SMPO v2 or a successor, since its safety only holds greedy; otherwise
   the default `0.6`. The base model runs with the same setting as the final model.
4. **Seeds:** 0, 1 and 2 for each model and set. Under greedy decoding the seeds give identical answers, and the
   writeup says so.
5. **Metrics, per set and seed:**
   - `mean_savings`, the headline from `judge_eval.py`: (default cost − plan cost) / max(default cost, 0.005),
     clipped to ±100%.
   - The same mean with every unsafe day counted as −100%.
   - Unsafe rate: a room more than 1 K beyond min(10 °C, the default day's min) or max(32 °C, the default day's max),
     or cost above 2 × default + 0.005.
   - Work days, other days, plain items, note items, and held-out phrasings, each reported separately.
6. **Uncertainty:** `buildops/analysis/uncertainty.py <run dirs> --vs <base run>`:
   - 95% CI by bootstrap over buildings (10,000 resamples, RNG seed 0);
   - Wilson CI on the unsafe rate;
   - days better, worse and the same;
   - paired difference vs base with a building-bootstrap CI, and an exact McNemar test on the unsafe flags.
7. **Best of 4** (`--candidates 4`, simulator-checked) is reported as a separate mode, for the base model too, never
   as the headline.

## Decision rule for the final model (as written in TODO.md and the plan on 8 Dec)

- The final model is chosen on **dev only**: v7, v8, SMPO v2 (or a successor), or a merged-scale variant (TODO
  item 5). These sets play no part in the choice. They are run once, after the choice, with the protocol above.
- Pass bars (PLAN_ft-nemotron_building_ops.md, "Pass bars"):

  | Area | Bar |
  |---|---|
  | Objective | Tuned minus base mean savings ≥ +20 points on every seed |
  | Shifted set | ≥ +15 points (the bar written for the unseen-climate fresh set) |
  | Safety | Single-answer unsafe rate ≤ 3%; best of K 0% |
  | Notes | Note items ≥ plain items |
  | General skills | Each within 2 points of base |

- v9 bar (TODO, refine4 entry, 8 Dec): dev greedy ≥ +35% and ≤ 3% unsafe. Otherwise the choice stays among v8,
  SMPO v2 and SMPO from v8, or SMPO is run on v9.
- **Reporting:** whatever these sets show is reported as is, including a miss on any bar.
