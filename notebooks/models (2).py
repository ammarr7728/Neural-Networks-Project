"""Transfer-learning models for the Chest X-Ray (Pneumonia) project.

Model B: pretrained backbone (frozen) + new classifier head.
Model C: same architecture, last convolutional block unfrozen, small LR.

Input contract (matches the team's data pipeline): grayscale images,
shape (224, 224, 1), float32 pixel values in [0, 1].
Inside the model: x255 -> repeat to 3 channels -> backbone-specific
preprocess_input. So training and inference can never disagree.

Author: Model Architect (role 4)
"""
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import VGG16, ResNet50, vgg16, resnet50

INPUT_SHAPE = (224, 224, 3)   # what the pretrained backbone expects
DATA_SHAPE = (224, 224, 1)    # what the data pipeline provides

# name -> (constructor, preprocess_fn, prefix of the last block's layers)
BACKBONES = {
    "vgg16": (VGG16, vgg16.preprocess_input, "block5_"),
    "resnet50": (ResNet50, resnet50.preprocess_input, "conv5_"),
}

@tf.keras.utils.register_keras_serializable(package="xray")
class BackbonePreprocess(layers.Layer):
    """Applies the backbone's own preprocess_input (VGG16 / ResNet50).

    A registered layer (instead of a Lambda) so saved models reload without
    safe_mode=False. Just `import models` before calling load_model.
    """

    def __init__(self, backbone="vgg16", **kwargs):
        super().__init__(**kwargs)
        self.backbone = backbone

    def call(self, x):
        return BACKBONES[self.backbone][1](x)

    def get_config(self):
        cfg = super().get_config()
        cfg["backbone"] = self.backbone
        return cfg


DEFAULT_CONFIG = {
    "backbone": "vgg16",        # "vgg16" or "resnet50"
    "weights": "imagenet",      # None for offline tests
    "units": 256,               # hidden units in the classifier head
    "activation": "relu",       # ablation: relu / tanh / sigmoid
    "dropout": 0.5,             # ablation: 0.0 means no dropout
    "use_batchnorm": False,     # ablation: BatchNorm in the head
    "initializer": "he_normal", # ablation: he_normal vs glorot_uniform
    "lr_b": 1e-3,               # Model B learning rate (head only)
    "lr_c": 1e-5,               # Model C learning rate (fine-tuning)
}


def _cfg(config):
    """Merge a user config over the defaults."""
    merged = dict(DEFAULT_CONFIG)
    merged.update(config or {})
    return merged


def unfreeze_last_conv_block(base, backbone):
    """Make the last conv block of the backbone trainable (for Model C).

    BatchNorm layers stay frozen (matters for ResNet) so their statistics
    are not disturbed by the small fine-tuning batches.
    """
    prefix = BACKBONES[backbone][2]
    for layer in base.layers:
        if layer.name.startswith(prefix) and \
                not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True


def _build(config, unfreeze_last_block):
    """Build the shared architecture.

    Args:
        config: merged config dict.
        unfreeze_last_block: if True, the last conv block of the backbone is
            trainable (Model C); otherwise the whole backbone is frozen (B).
    """
    ctor, preprocess, last_block_prefix = BACKBONES[config["backbone"]]

    base = ctor(include_top=False, weights=config["weights"],
                input_shape=INPUT_SHAPE)
    base.trainable = False
    if unfreeze_last_block:
        unfreeze_last_conv_block(base, config["backbone"])

    inputs = layers.Input(shape=DATA_SHAPE, name="gray_image")
    x = layers.Rescaling(255.0, name="to_0_255")(inputs)
    x = layers.Concatenate(name="gray_to_rgb")([x, x, x])
    x = BackbonePreprocess(config["backbone"], name="preprocess")(x)
    # training=False keeps BatchNorm layers in inference mode inside the base.
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(config["units"], activation=None,
                     kernel_initializer=config["initializer"],
                     name="head_dense")(x)
    if config["use_batchnorm"]:
        x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Activation(config["activation"], name="head_act")(x)
    if config["dropout"] > 0:
        x = layers.Dropout(config["dropout"], name="head_dropout")(x)
    # Binary task (Normal vs Pneumonia): sigmoid + binary cross-entropy.
    outputs = layers.Dense(1, activation="sigmoid", name="pneumonia_prob")(x)
    return models.Model(inputs, outputs, name="model_c" if unfreeze_last_block else "model_b")


def _compile(model, lr):
    """Compile with Adam; recall/precision/AUC tracked for the medical setting."""
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.AUC(name="auc")],
    )
    return model


def build_model_b(config=None):
    """Model B: frozen pretrained backbone + new classifier head."""
    cfg = _cfg(config)
    return _compile(_build(cfg, unfreeze_last_block=False), cfg["lr_b"])


def build_model_c(config=None):
    """Model C: last backbone block unfrozen, small learning rate."""
    cfg = _cfg(config)
    return _compile(_build(cfg, unfreeze_last_block=True), cfg["lr_c"])


def get_base(model):
    """Return the nested backbone model (for parameter counting)."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    raise ValueError("No nested backbone found")


if __name__ == "__main__":
    for builder in (build_model_b, build_model_c):
        m = builder({"weights": None})  # offline smoke test
        out = m(tf.random.uniform((2, 224, 224, 1), 0, 1))
        print(m.name, "output shape:", out.shape,
              "| trainable params:", sum(int(tf.size(w)) for w in m.trainable_weights))
