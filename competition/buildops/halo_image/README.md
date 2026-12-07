# Only for running inside Halo's image

Not used by our own runs. Locally we use the starter kit's environment, and on Modal the image installs the same
packages, including real numba.

The judges rerun our eval in Halo's public training image, which installs nothing and lacks the simulator's
packages. This folder holds what the simulator needs there:

- `site_packages/`: pure-Python packages copied with their licences and metadata (gin-config, gymnasium,
  farama-notifications, holidays, importlib_resources).
- `shims/`: stand-ins. `cv2.py` provides the three floor-plan functions, checked by `check_cv2_shim.py`.
  `numba.py` runs the two compiled functions as plain Python: identical results, about 3x slower.
  matplotlib, seaborn and plotly only need to import; any call raises.

Use: `PYTHONPATH=buildops/halo_image/shims:buildops/halo_image/site_packages:<starter kit>:buildops`.
Checked Dec 7: Atlanta and Denver days identical to the official runs to the last digit, in `halo:blackwell-1.3.0`.
