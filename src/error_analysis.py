"""Error analysis of a saved Model A on the TEST set (diagnostic only -- never tune on it).

Usage:
    python -m src.error_analysis --run modelA_crop_s42

Outputs (results/):
    test_predictions_<run>.csv   per-image label, probability, original size, aspect ratio
    error_samples_<run>.png      random sample of high-/medium-confidence FPs and FNs
and prints the false-positive rate of NORMAL images per aspect-ratio tertile.
The sample is drawn with a fixed seed (not cherry-picked) and is NOT proportional to the
real error distribution, so category counts from it are illustrative only.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.data_utils import CACHE_PATH, ROOT, load_all, load_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run id, model file models/model_a_<run>.keras")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tensorflow as tf

    print("cache:", CACHE_PATH.name)
    d = load_all()
    te = d["split"] == 2
    s = load_splits()
    X, y = s["X_test"], s["y_test"]
    W, H = d["orig_w"][te], d["orig_h"][te]
    asp = W / H

    model = tf.keras.models.load_model(ROOT / "models" / f"model_a_{a.run}.keras")
    p = model.predict(X[..., None].astype("float32"), verbose=0).ravel()
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    df = pd.DataFrame({"y": y, "p": p, "pred": (p >= 0.5).astype(int), "w": W, "h": H, "aspect": asp})
    df.to_csv(res / f"test_predictions_{a.run}.csv", index_label="test_index")

    fp = (y == 0) & (p >= 0.5)
    fn = (y == 1) & (p < 0.5)
    print(f"FP={int(fp.sum())}  FN={int(fn.sum())}  FP with p>0.9={int((fp & (p > .9)).sum())}  "
          f"FP with 0.5<=p<0.7={int((fp & (p < .7)).sum())}")
    n = df[df.y == 0].copy()
    n["fp"] = n.pred == 1
    n["aspect_bin"] = pd.qcut(n.aspect, 3, labels=["narrow", "mid", "wide"])
    print("FP rate of NORMAL images by aspect tertile:")
    print(n.groupby("aspect_bin", observed=True).fp.agg(["mean", "count"]).round(3))

    rng = np.random.default_rng(a.seed)
    groups = [("FP p>0.9", np.where(fp & (p > .9))[0], 8), ("FP 0.5-0.9", np.where(fp & (p <= .9))[0], 7),
              ("FN", np.where(fn)[0], 5)]
    picks = [(tag, i) for tag, ids, k in groups for i in rng.choice(ids, min(k, len(ids)), replace=False)]
    fig, ax = plt.subplots(4, 5, figsize=(14, 12))
    for axi in ax.ravel():
        axi.axis("off")
    for axi, (tag, i) in zip(ax.ravel(), picks):
        axi.imshow(X[i], cmap="gray")
        axi.set_title(f"{tag}\np={p[i]:.2f} asp={asp[i]:.2f} {W[i]}x{H[i]}", fontsize=8)
    plt.tight_layout()
    fig.savefig(res / f"error_samples_{a.run}.png", dpi=120)
    print("saved figure and predictions CSV to", res)


if __name__ == "__main__":
    main()
