"""Build the baselines-vs-Model-A table (markdown) from results/*.json.

Usage: python -m src.compare [--split val|test] [--model-a-runs RUN_ID [RUN_ID ...]]

With several runs (seeds) the Model A row is the mean over those runs.

Baselines that have no results for the requested split (e.g. --split test but the
baseline was run without --eval-test) are skipped with a message.
"""
import argparse
import json

from src.data_utils import ROOT

RES = ROOT / "results"
COLS = [("accuracy", "Acc"), ("recall_pneumonia", "Recall PNEU"), ("recall_normal", "Recall NORM"),
        ("precision_pneumonia", "Prec PNEU"), ("macro_f1", "Macro-F1"), ("auc", "AUC")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--model-a-runs", nargs="+", default=None,
                    help="run id(s); several ids -> mean over seeds. Default: most recently written modelA_*.json")
    a = ap.parse_args()

    rows = []
    for f in sorted(RES.glob("baseline_*.json")):
        r = json.loads(f.read_text())
        if a.split not in r:
            print(f"[skip] {f.name}: no '{a.split}' results (re-run with --eval-test for the final test table)")
            continue
        rows.append((f.stem.replace("baseline_", ""), r[a.split], r.get("params", 0)))

    files = [RES / f"{r}.json" for r in a.model_a_runs] if a.model_a_runs else \
        sorted(RES.glob("modelA_*.json"), key=lambda p: p.stat().st_mtime)[-1:]
    loaded = [json.loads(f.read_text()) for f in files if f.exists()]
    loaded = [r for r in loaded if a.split in r]
    if loaded:
        keys = loaded[0][a.split].keys()
        mean = {k: sum(r[a.split][k] for r in loaded) / len(loaded) for k in keys if isinstance(loaded[0][a.split][k], float)}
        label = f"Model A ({loaded[0]['run_id']})" if len(loaded) == 1 else f"Model A (mean of {len(loaded)} seeds)"
        rows.append((label, mean, loaded[0]["params"]))
    else:
        print(f"[skip] no Model A results for split '{a.split}'")

    out = ["| Model | Params | " + " | ".join(c for _, c in COLS) + " |",
           "|---|---|" + "---|" * len(COLS)]
    for n, m, p in rows:
        out.append(f"| {n} | {p:,} | " + " | ".join(f"{m[k]:.3f}" for k, _ in COLS) + " |")
    text = "\n".join(out)
    print(text)
    RES.mkdir(exist_ok=True)
    (RES / f"baseline_vs_model_a_{a.split}.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
