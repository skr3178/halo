# Only for running inside Halo's images

Not used by our own runs. Locally we use the starter kit's environment, and on Modal the image installs the same
packages, including real numba.

The judges rerun our eval in Halo's public images, which lack some of the simulator's packages. Since 7 Dec,
judge_eval.py first installs the missing ones, pinned, into a separate folder (allowed by the Discord FAQ: "A pinned
pip install at the start of the command counts as a patched image"). Tested 7 Dec in both images:

| Image | Installed at start | numba | Default-plan costs vs our local runs |
|---|---|---|---|
| vllm-0.32.0-1.3.0 | 12 packages, 26 s | the image's own 0.65 | identical, 8 of 8 |
| blackwell-1.3.0 | 7 packages incl. numba 0.65 + llvmlite 0.47, 15 s | installed | identical, 8 of 8 |

This folder is the fallback (no network) and holds the stand-ins:

- `site_packages/`: pure-Python packages copied with their licences and metadata (gin-config, gymnasium,
  farama-notifications, holidays, importlib_resources).
- `shims/`: stand-ins. `cv2.py` provides the three floor-plan functions, checked by `check_cv2_shim.py`.
  `numba.py` runs the two compiled functions as plain Python: identical results, about 3x slower.
  matplotlib, seaborn and plotly only need to import; any call raises.

Use: `PYTHONPATH=buildops/halo_image/shims:buildops/halo_image/site_packages:<starter kit>:buildops`.
Checked Dec 7: Atlanta and Denver days identical to the official runs to the last digit, in `halo:blackwell-1.3.0`.
