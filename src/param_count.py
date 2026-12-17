"""Check the hand-computed parameter counts (src/hand_counts.py) against Keras.

Run from the repo root:  python -m src.param_count
Writes experiments/hand_parameter_counts.csv (the table for the report).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import hand_counts
from src.models_transfer import build_model_b, build_model_c, get_base


def keras_trainable(layer):
    """Number of trainable parameters of one layer, as Keras sees it."""
    return int(sum(np.prod(w.shape) for w in layer.trainable_weights))


def compare(model, units, use_batchnorm=False):
    """Return a DataFrame: layer, output shape, formula, hand, keras, trainable."""
    base = get_base(model)
    hand_rows = {r[0]: r for r in hand_counts.vgg16_table() + hand_counts.head_table(
        units, use_batchnorm=use_batchnorm)}
    rows = []
    for part, layer_list in [("VGG16 base", base.layers),
                             ("Head", [l for l in model.layers if l is not base])]:
        for layer in layer_list:
            name = "input_layer" if part == "VGG16 base" and layer.name.startswith("input") \
                else layer.name
            _, shape, formula, hand = hand_rows[name]
            rows.append({"part": part, "layer": layer.name, "output_shape": str(shape),
                         "formula": formula, "hand": hand,
                         "keras": layer.count_params(),
                         "trainable": keras_trainable(layer),
                         "match": hand == layer.count_params()})
    return pd.DataFrame(rows)


def main(out_dir="experiments", units=256):
    """Print and save the hand-vs-Keras table for Models B and C."""
    for builder in (build_model_b, build_model_c):
        model = builder({"weights": None, "units": units})  # weights do not change counts
        table = compare(model, units)
        total = int(table["hand"].sum())
        trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
        print(f"\n=== {model.name} ===")
        print(table.to_string(index=False))
        print(f"hand total {total:,} | keras total {model.count_params():,} "
              f"| trainable {trainable:,} | all match: {bool(table['match'].all())}")
        assert table["match"].all() and total == model.count_params()
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        table.to_csv(Path(out_dir) / f"hand_parameter_counts_{model.name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="experiments")
    parser.add_argument("--units", type=int, default=256)
    args = parser.parse_args()
    main(args.out_dir, args.units)