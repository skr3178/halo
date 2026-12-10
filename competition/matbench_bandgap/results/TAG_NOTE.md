# Eval tag -> checkpoint (Brev run mb-mc, 9-10 Dec)
The run's epoch loop sorted checkpoints by text, not step number, so its tags are swapped:
- v3e1, v3e1_r2, v3e1_r3, v3e1h, general/v3e1 = checkpoint-1326 = EPOCH 2
- v3e2, v3e2_r2, v3e2_r3, v3e2h, general/v3e2 = checkpoint-663  = EPOCH 1
pick_upload.py was patched on the VM before step 7 to read this mapping from logs/run.log (choice.json has "eval_tag").
scripts/brev_mb_run.sh is fixed for future runs (numeric sort on the step).
