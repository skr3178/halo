"""Check the OpenCV replacements in shims/cv2.py against real OpenCV on every floor plan we have.
Run with the starter kit's Python (it has OpenCV): .venv/bin/python buildops/halo_image/check_cv2_shim.py <floor_plan.npy ...>"""
import importlib.util, sys
import cv2 as real
import numpy as np
spec = importlib.util.spec_from_file_location("shim", __file__.replace("check_cv2_shim.py", "shims/cv2.py"))
shim = importlib.util.module_from_spec(spec); spec.loader.exec_module(shim)
bad = 0; n_dt = 0
for path in sys.argv[1:]:
    fp = np.load(path)
    for conn in (4, 8):
        for img in (fp.astype(np.uint8), (fp == 0).astype(np.uint8)):
            a = real.connectedComponentsWithStats(img, connectivity=conn)[1]
            b = shim.connectedComponentsWithStats(img, connectivity=conn)[1]
            if not np.array_equal(a, b): bad += 1; print("labels differ:", path, conn)
    labels = real.connectedComponentsWithStats(fp.astype(np.uint8), connectivity=4)[1]
    for k in list(range(1, int(labels.max()) + 1))[:40]:
        zero = (labels != k).astype(np.uint8)
        a = real.distanceTransform(zero, real.DIST_L2, 3)
        b = shim.distanceTransform(zero, shim.DIST_L2, 3)
        n_dt += 1
        if not np.array_equal(a, b):
            bad += 1; print("distance differs:", path, k, float(np.abs(a - b).max()), "after rounding equal:", np.array_equal(np.round(a, 2), np.round(b, 2)))
print(f"checked {len(sys.argv) - 1} floor plans, {n_dt} distance transforms: {'ALL EXACT' if bad == 0 else str(bad) + ' differences'}")
