"""Hand-computed layer shapes and parameter counts (no TensorFlow needed).

Everything here is derived from the architecture definition and the formulas
in the project spec, NOT from model.summary(). src/param_count.py then checks
these numbers against Keras layer by layer.

    Dense  = inputs * units + units
    Conv2D = (F * F * C_in + 1) * filters
"""

# (block, number of convs, filters) of VGG16; every conv is 3x3, padding "same",
# every block ends with a 2x2 max-pool (stride 2) that halves height and width.
VGG16_BLOCKS = [(1, 2, 64), (2, 2, 128), (3, 3, 256), (4, 3, 512), (5, 3, 512)]


def conv_params(kernel, c_in, filters):
    """Conv2D parameters: (F*F*C_in + 1) * filters."""
    return (kernel * kernel * c_in + 1) * filters


def dense_params(n_in, units):
    """Dense parameters: inputs * units + units."""
    return n_in * units + units


def vgg16_table(input_size=224, channels=3):
    """Rows (layer, output_shape, formula, params) for the VGG16 conv base."""
    rows = [("input_layer", (input_size, input_size, channels), "no weights", 0)]
    size, c_in = input_size, channels
    for block, n_convs, filters in VGG16_BLOCKS:
        for i in range(1, n_convs + 1):
            rows.append((f"block{block}_conv{i}", (size, size, filters),
                         f"(3x3x{c_in}+1)x{filters}", conv_params(3, c_in, filters)))
            c_in = filters
        size //= 2
        rows.append((f"block{block}_pool", (size, size, filters), "no weights", 0))
    return rows


def head_table(units=256, backbone_out=(7, 7, 512), use_batchnorm=False):
    """Rows for everything around the backbone (rescaling ... sigmoid output)."""
    h, w, c = backbone_out
    size = 224
    rows = [
        ("gray_image", (size, size, 1), "no weights", 0),
        ("to_0_255", (size, size, 1), "no weights", 0),
        ("gray_to_rgb", (size, size, 3), "no weights", 0),
        ("preprocess", (size, size, 3), "no weights", 0),
        ("gap", (c,), f"{h}x{w}x{c} -> {c}, no weights", 0),
        ("head_dense", (units,), f"{c}x{units}+{units}", dense_params(c, units)),
    ]
    if use_batchnorm:
        rows.append(("head_bn", (units,), f"4x{units}", 4 * units))
    rows += [
        ("head_act", (units,), "no weights", 0),
        ("head_dropout", (units,), "no weights", 0),
        ("pneumonia_prob", (1,), f"{units}x1+1", dense_params(units, 1)),
    ]
    return rows


def totals(units=256, use_batchnorm=False):
    """Return dict with base, head, total and trainable counts for B and C."""
    base = sum(r[3] for r in vgg16_table())
    head = sum(r[3] for r in head_table(units, use_batchnorm=use_batchnorm))
    block5 = sum(r[3] for r in vgg16_table() if r[0].startswith("block5_"))
    bn_total = 4 * units if use_batchnorm else 0       # gamma, beta, mean, var
    bn_trainable = 2 * units if use_batchnorm else 0   # only gamma, beta are trained
    head_trainable = head - bn_total + bn_trainable
    return {
        "base": base, "head": head, "total": base + head,
        "trainable_B": head_trainable,
        "trainable_C": head_trainable + block5,
    }


if __name__ == "__main__":
    print(totals())