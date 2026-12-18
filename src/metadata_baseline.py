"""Metadata-only diagnostic baseline: predict the label from the ORIGINAL image size alone.

Features: width, height, aspect ratio, area. No pixels are used. If this beats the trivial
baseline by a lot, the dataset contains an acquisition shortcut (class-correlated image
geometry) that image models may exploit instead of lung content.

Fitted on TRAIN only. Test is evaluated only with --eval-test.
Writes results/baseline_metadata_only.json (picked up by src.compare).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from src.data_utils import ROOT, SEED, load_all
from src.metrics import evaluate_binary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-test", action="store_true")
    a = ap.parse_args()

    d = load_all()
    w, h = d["orig_w"].astype(float), d["orig_h"].astype(float)
    F = np.c_[w, h, w / h, w * h]
    y, sp = d["y"], d["split"]
    t0 = time.time()
    clf = GradientBoostingClassifier(random_state=SEED).fit(F[sp == 0], y[sp == 0])
    out = {"train_time_s": time.time() - t0, "params": 0}
    for name, code in (("val", 1),) + ((("test", 2),) if a.eval_test else ()):
        m = sp == code
        out[name] = evaluate_binary(y[m], clf.predict_proba(F[m])[:, 1])
        print(f"metadata_only {name}: AUC={out[name]['auc']:.3f} acc={out[name]['accuracy']:.3f} "
              f"recall(NORM)={out[name]['recall_normal']:.3f}")
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    (res / "baseline_metadata_only.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
