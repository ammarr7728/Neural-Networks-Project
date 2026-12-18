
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

    set_seed(seed)
    tf.keras.backend.clear_session()

    model_dir = Path(config["paths"]["model_dir"])
    experiment_dir = Path(config["paths"]["experiment_dir"])

    model_dir.mkdir(parents=True, exist_ok=True)
    experiment_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds, class_weights = load_datasets(config)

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

    configured_path = Path(config["paths"]["best_model"])

    best_model_path = configured_path.with_name(
        f"{configured_path.stem}_seed_{seed}"
        f"{configured_path.suffix}"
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

    model.summary()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config["training"]["epochs"],
        class_weight=class_weights,
        callbacks=[checkpoint, early_stopping],
    )

    history_path = (
        experiment_dir / f"training_history_seed_{seed}.csv"
    )

    history_df = pd.DataFrame(history.history)
    history_df.to_csv(history_path, index=False)

    best_epoch = int(
        np.argmax(history.history["val_recall"])
    )

    result = {
        "seed": seed,
        "best_epoch": best_epoch + 1,
        "val_recall": history.history["val_recall"][best_epoch],
        "val_precision": history.history["val_precision"][best_epoch],
        "val_accuracy": history.history["val_accuracy"][best_epoch],
        "val_auc": history.history["val_auc"][best_epoch],
        "model_path": str(best_model_path),
    }

    print(f"\nSeed {seed} completed successfully!")
    print("Best model:", best_model_path)
    print("Training history:", history_path)
    print("Best validation recall:", result["val_recall"])

    return result


def train(config_path):
    config = load_config(config_path)

    seeds = config["reproducibility"]["seeds"]

    print("Seeds to train:", seeds)

    results = []

    for seed in seeds:
        result = train_one_seed(config, seed)
        results.append(result)

    experiment_dir = Path(config["paths"]["experiment_dir"])

    comparison_path = experiment_dir / "seed_comparison.csv"

    pd.DataFrame(results).to_csv(
        comparison_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("ALL TRAINING EXPERIMENTS COMPLETED!")
    print("=" * 60)

    print(pd.DataFrame(results).to_string(index=False))
    print("\nComparison saved at:", comparison_path)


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
