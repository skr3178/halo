# Metallic glass and steels scores

Scores behind the glass and steels rows of the writeup, three runs per model (same eval sets as Matbench test, split 0).

| Folder | Model | Run |
|---|---|---|
| base_v3x, base_v3x_r2, base_v3x_r3 | untrained gpt-oss-20b | 1, 2, 3 |
| v3x_ep1, v3x_ep1_r2, v3x_ep1_r3 | ours, epoch 1 (shipped) | 1, 2, 3 |

Means of the 3 runs: glass ROC AUC 0.827 (untrained) and 0.939 (ours); steels error 115.0 MPa and 114.9 MPa.
