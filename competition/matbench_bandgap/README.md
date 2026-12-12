# Matbench band gap on gpt-oss-20b (Halo ft-gpt-oss)

- `configs/matbench-gptoss-sft-v3.yaml`: the Halo SFT config (1 x H100, 2 epochs, seed 0).
- `scripts/build_v2.py --hints all --dc --holdout [--extra_tests]`: builds training rows and eval prompts from the
  Matbench data and the computed/literature sources (sources, links and licences: WRITEUP.md, "Third-party models and data", and the dataset card). `scripts/assemble_v3.py`
  adds the general replay rows. `scripts/brev_mb_run.sh`: the full run as executed (data, baselines, training, evals).
- `scripts/vm_eval.py`: serves a model with vLLM and runs the prompt evals and the general check;
  `scripts/score_sft.py`, `scripts/score_extra.py`: scoring.
- `eval_data/`: every eval prompt file (Matbench val/test for all four tasks, fresh, blind).
- `results/`: epoch choice, general-check summaries, all scored runs, merged-weight checksums.
- `RESULTS.md`: all tables. v3 eval tags: v3e1 = epoch 2, v3e2 = epoch 1 (`results/TAG_NOTE.md`).
