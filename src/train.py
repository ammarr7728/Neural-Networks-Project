
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

from src.data import load_datasets
from src.models import build_model


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def train_one_seed(config, seed):

    print("\n" + "=" * 60)
    print(f"STARTING TRAINING - SEED {seed}")
    print("=" * 60)

    tf.keras.backend.clear_session()
    set_seed(seed)

    model_dir = Path(config["paths"]["model_dir"])
    experiment_dir = Path(config["paths"]["experiment_dir"])

    model_dir.mkdir(parents=True, exist_ok=True)
    experiment_dir.mkdir(parents=True, exist_ok=True)

    # Load datasets
    train_ds, val_ds, test_ds, class_weights = load_datasets(config)

    # Build model
    model = build_model(config)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config["training"]["learning_rate"]
        ),
        loss=config["model"]["loss"],
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )

    # Unique model path for each seed
    base_path = Path(config["paths"]["best_model"])

    best_model_path = base_path.with_name(
        f"{base_path.stem}_seed_{seed}{base_path.suffix}"
    )

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(best_model_path),
        monitor="val_recall",
        mode="max",
        save_best_only=True,
        verbose=1,
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_recall",
        mode="max",
        patience=config["training"].get("patience", 5),
        restore_best_weights=True,
        verbose=1,
    )

    # Train
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config["training"]["epochs"],
        class_weight=class_weights,
        callbacks=[checkpoint, early_stopping],
    )

    # Save training history
    history_path = (
        experiment_dir / f"training_history_seed_{seed}.csv"
    )

    history_df = pd.DataFrame(history.history)
    history_df.to_csv(history_path, index=False)

    # Get best validation recall
    best_epoch = int(
        np.argmax(history.history["val_recall"]) + 1
    )

    best_val_recall = float(
        max(history.history["val_recall"])
    )

    result = {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_trained": len(history.history["loss"]),
        "best_val_recall": best_val_recall,
        "model_path": str(best_model_path),
        "history_path": str(history_path),
    }

    print("\nSeed completed:", seed)
    print("Best validation recall:", best_val_recall)
    print("Best epoch:", best_epoch)
    print("Model saved:", best_model_path)
    print("History saved:", history_path)

    return result


def train(config_path):

    config = load_config(config_path)

    seeds = config.get(
        "reproducibility", {}
    ).get(
        "seeds",
        [config["training"]["seed"]]
    )

    results = []

    for seed in seeds:
        result = train_one_seed(config, seed)
        results.append(result)

    # Save comparison table
    experiment_dir = Path(config["paths"]["experiment_dir"])
    experiment_dir.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    results_path = experiment_dir / "seed_comparison.csv"

    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 60)
    print("ALL TRAINING EXPERIMENTS COMPLETED")
    print("=" * 60)

    print(results_df.to_string(index=False))
    print("\nResults saved at:", results_path)

    return results_df


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train Chest X-Ray Pneumonia Classifier"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml"
    )

    args = parser.parse_args()

    train(args.config)
