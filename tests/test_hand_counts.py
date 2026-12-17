"""Hand parameter counts (spec 3.4). No TensorFlow needed."""
from src import hand_counts as H


def test_conv_and_dense_formulas():
    assert H.conv_params(3, 3, 64) == 1792            # (3*3*3+1)*64
    assert H.dense_params(512, 256) == 131_328        # 512*256+256


def test_vgg16_base_total():
    assert sum(r[3] for r in H.vgg16_table()) == 14_714_688


def test_totals_without_batchnorm():
    t = H.totals(256)
    assert t["head"] == 131_585 and t["total"] == 14_846_273
    assert t["trainable_B"] == 131_585
    assert t["trainable_C"] == 131_585 + 7_079_424    # + block5 (3 convs)


def test_totals_with_batchnorm():
    t = H.totals(256, use_batchnorm=True)
    assert t["head"] == 131_585 + 4 * 256             # gamma, beta, mean, var
    assert t["trainable_B"] == 131_585 + 2 * 256      # only gamma and beta are trained


def test_last_backbone_shape():
    rows = H.vgg16_table()
    assert rows[-1][0] == "block5_pool" and rows[-1][1] == (7, 7, 512)
