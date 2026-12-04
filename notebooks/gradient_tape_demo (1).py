"""Manual training step with tf.GradientTape on Model B.

Shows the four things the spec asks for: forward pass, loss, gradients,
weight update, and that the loss decreases. Uses a synthetic fixed batch
so it runs without the dataset; swap in a real batch from the data
pipeline once it exists.
"""
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from models import build_model_b

tf.random.set_seed(42)
np.random.seed(42)

model = build_model_b({"weights": "imagenet", "dropout": 0.5})
loss_fn = tf.keras.losses.BinaryCrossentropy()
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)


@tf.function
def train_step(images, labels):
    """One manual optimisation step; returns the scalar loss."""
    with tf.GradientTape() as tape:
        preds = model(images, training=True)      # 1. forward pass (dropout on)
        loss = loss_fn(labels, preds)             # 2. loss
    grads = tape.gradient(loss, model.trainable_variables)        # 3. gradients
    optimizer.apply_gradients(zip(grads, model.trainable_variables))  # 4. update
    return loss


# Synthetic batch: 16 fake "X-rays" with random binary labels.
images = tf.random.uniform((16, 224, 224, 1), 0, 1)  # same format as the data pipeline
labels = tf.cast(tf.random.uniform((16, 1), 0, 2, dtype=tf.int32), tf.float32)

losses = []
for step in range(30):
    loss = float(train_step(images, labels))
    losses.append(loss)
    if step % 5 == 0:
        print(f"step {step:2d}  loss = {loss:.4f}")

assert losses[-1] < losses[0], "loss did not decrease"
print(f"\nLoss went from {losses[0]:.4f} to {losses[-1]:.4f}")

plt.plot(losses, marker="o")
plt.xlabel("step")
plt.ylabel("binary cross-entropy")
plt.title("Manual GradientTape training (Model B, one fixed batch)")
plt.savefig("gradient_tape_loss.png", dpi=150, bbox_inches="tight")
