# Locked test set (Name that LLM, ft-mistral)

540 texts: 30 prompts x 18 authors. Locked on 10 Dec 2026 before any trained model was scored on it;
`test_lock.json` holds the rule (seed 20261210, 30 of the 150 official prompts) and the sha256 of every text.
No test prompt, and no text, appears in training (overlap check: 0 shared prompts, 0 exact or normalised
matches, 0 shared 13-word runs across 120,736 training texts).

- `clf_test.jsonl`: the texts as the classifier sees them (system + user message), with the author label.
- `test_sft.jsonl`: the same texts as a question to a chat model (used for the base model).
- `labels.json`: the 18 authors, in score-head order.

Source: Kaggle "Name That LLM" competition data, CC BY-SA 4.0. This folder is released under CC BY-SA 4.0.
