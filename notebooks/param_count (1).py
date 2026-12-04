"""Hand-computed parameter counts vs. Keras for Model B and Model C.

Formulas (from the project spec):
    Dense  = inputs * units + units
    Conv2D = (F * F * C_in + 1) * filters
    BatchNorm = 4 * channels (gamma, beta, moving mean, moving var)
"""
import numpy as np
from tensorflow.keras import layers

from models import build_model_b, build_model_c, get_base


def hand_count(layer):
    """Return the hand-computed parameter count for a layer, or None if the
    layer type has no formula here (pooling, activation, input: 0 params)."""
    if isinstance(layer, layers.Conv2D):
        f_h, f_w = layer.kernel_size
        c_in = layer.input.shape[-1]
        return (f_h * f_w * c_in + 1) * layer.filters
    if isinstance(layer, layers.Dense):
        return layer.input.shape[-1] * layer.units + layer.units
    if isinstance(layer, layers.BatchNormalization):
        return 4 * layer.input.shape[-1]
    return 0


def check_layers(title, layer_list):
    """Print a table of hand vs Keras counts and return the total mismatch."""
    print(f"\n=== {title} ===")
    print(f"{'layer':28s}{'output shape':26s}{'hand':>12s}{'keras':>12s}  ok")
    bad = 0
    for layer in layer_list:
        hand, keras = hand_count(layer), layer.count_params()
        ok = hand == keras
        bad += not ok
        print(f"{layer.name:28s}{str(layer.output.shape):26s}"
              f"{hand:12,d}{keras:12,d}  {'OK' if ok else 'MISMATCH'}")
    return bad


def main():
    for builder in (build_model_b, build_model_c):
        model = builder({"weights": None})  # weights do not change counts
        base = get_base(model)
        bad = check_layers(f"{model.name}: backbone ({base.name})", base.layers)
        head = [l for l in model.layers if l is not base]
        bad += check_layers(f"{model.name}: head", head)
        trainable = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
        total = model.count_params()
        print(f"\nTotal: {total:,} | trainable: {trainable:,} | "
              f"frozen: {total - trainable:,} | mismatches: {bad}")


if __name__ == "__main__":
    main()
