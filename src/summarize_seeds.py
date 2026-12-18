"""Mean +- std over several seeds of Model A, read from results/<run_id>.json.

Usage:
    python -m src.summarize_seeds --runs modelA_crop_s42 modelA_crop_s43 modelA_crop_s44 --split val
    python -m src.summarize_seeds --runs ... --split test      # final report only
"""
import argparse
import json

import numpy as np

from src.data_utils import ROOT

RES = ROOT / "results"
KEYS = ["accuracy", "recall_pneumonia", "recall_normal", "precision_pneumonia", "macro_f1", "auc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()

    results = [json.loads((RES / f"{r}.json").read_text()) for r in a.runs]
    missing = [r["run_id"] for r in results if a.split not in r]
    if missing:
        raise SystemExit(f"No '{a.split}' results in: {missing}")
    lines = [f"| Metric ({a.split}, n={len(results)} seeds) | mean ± std | per-seed |", "|---|---|---|"]
    for k in KEYS:
        v = np.array([r[a.split][k] for r in results])
        lines.append(f"| {k} | {v.mean():.3f} ± {v.std(ddof=1):.3f} | {', '.join(f'{x:.3f}' for x in v)} |")
    text = "\n".join(lines)
    print(text)
    RES.mkdir(exist_ok=True)
    (RES / f"seeds_{a.split}.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
