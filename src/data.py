
import os
import hashlib
import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight


CLASSES = {
    "NORMAL": 0,
    "PNEUMONIA": 1
}


def load_records(dataset_path, manifest_path):
    """
    Load images and patient IDs from the verified manifest.
    """

    df = pd.read_csv(manifest_path)

    required_columns = [
        "filename", "label", "hash", "patient_id"
    ]

    if df[required_columns].isna().any().any():
        raise ValueError("Manifest contains missing values.")

    df["path"] = df.apply(
        lambda row: os.path.join(
            dataset_path,
            row["label"],
            row["filename"]
        ),
        axis=1
    )

    missing = df[~df["path"].apply(os.path.isfile)]

    if not missing.empty:
        raise FileNotFoundError(
            f"{len(missing)} images are missing."
        )

    df["class_name"] = df["label"]
    df["label"] = df["label"].map(CLASSES)
    df["split"] = "all"

    if df["label"].isna().any():
        raise ValueError("Unknown class found in manifest.")

    df["label"] = df["label"].astype(int)

    if df["hash"].duplicated().any():
        raise ValueError("Duplicate hashes found in manifest.")

    print("Loaded images:", len(df))
    print("Unique patients:", df["patient_id"].nunique())

    return df


def clean_data(df):
    """
    Verify image readability and hashes.
    """

    valid_records = []

    for _, row in df.iterrows():

        try:
            with Image.open(row["path"]) as img:
                img.verify()

            with open(row["path"], "rb") as file:
                file_hash = hashlib.sha256(
                    file.read()
                ).hexdigest()

            if file_hash != row["hash"]:
                raise ValueError(
                    f"Hash mismatch: {row['filename']}"
                )

            valid_records.append(row.to_dict())

        except Exception as error:
            raise ValueError(
                f"Image verification failed: {row['path']}"
            ) from error

    clean = pd.DataFrame(valid_records)

    if clean.empty:
        raise ValueError("No valid images remain.")

    if clean["hash"].duplicated().any():
        raise ValueError("Duplicate images found.")

    return clean.reset_index(drop=True)


def split_data(df, seed=42):
    """
    Patient-level split:
    approximately 80% train, 10% validation, 10% test.
    """

    if df.empty:
        raise ValueError("No images available for splitting.")

    df = df.copy()

    if df["patient_id"].isna().any():
        raise ValueError("Missing patient IDs.")

    if df["label"].nunique() != 2:
        raise ValueError("Dataset must contain both classes.")

    # First split: reserve approximately 10% for testing.
    test_splitter = StratifiedGroupKFold(
        n_splits=10,
        shuffle=True,
        random_state=seed
    )

    train_val_idx, test_idx = next(
        test_splitter.split(
            df,
            df["label"],
            groups=df["patient_id"]
        )
    )

    train_val_df = df.iloc[train_val_idx].copy()
    test_df = df.iloc[test_idx].copy()

    # Second split: reserve approximately 10% for validation.
    val_splitter = StratifiedGroupKFold(
        n_splits=9,
        shuffle=True,
        random_state=seed
    )

    train_idx, val_idx = next(
        val_splitter.split(
            train_val_df,
            train_val_df["label"],
            groups=train_val_df["patient_id"]
        )
    )

    train_df = train_val_df.iloc[train_idx].copy()
    val_df = train_val_df.iloc[val_idx].copy()

    # Verify patient separation.
    train_patients = set(train_df["patient_id"])
    val_patients = set(val_df["patient_id"])
    test_patients = set(test_df["patient_id"])

    assert not train_patients & val_patients
    assert not train_patients & test_patients
    assert not val_patients & test_patients

    # Verify image separation.
    train_hashes = set(train_df["hash"])
    val_hashes = set(val_df["hash"])
    test_hashes = set(test_df["hash"])

    assert not train_hashes & val_hashes
    assert not train_hashes & test_hashes
    assert not val_hashes & test_hashes

    # Verify both classes exist in every split.
    for name, split_df in [
        ("train", train_df),
        ("validation", val_df),
        ("test", test_df)
    ]:
        if split_df["label"].nunique() != 2:
            raise ValueError(
                f"{name} does not contain both classes."
            )

    total = len(df)

    for name, split_df in [
        ("Train", train_df),
        ("Validation", val_df),
        ("Test", test_df)
    ]:
        print(
            f"{name}: {len(split_df)} "
            f"({len(split_df) / total:.1%})"
        )

        print(
            split_df["class_name"].value_counts().to_dict()
        )

    print("Unique patients:", df["patient_id"].nunique())
    print("Patient separation: PASSED")
    print("Duplicate separation: PASSED")

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True)
    )


def get_class_weights(train_df):
    """
    Calculate class weights using training data only.
    """

    classes = np.array([0, 1])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["label"].values
    )

    return {
        int(class_id): float(weight)
        for class_id, weight in zip(classes, weights)
    }


def preprocess_image(image_path, image_size=224):
    """
    Convert image to grayscale, resize and normalize.
    Output shape: (224, 224, 1)
    """

    image = Image.open(image_path).convert("L")

    image = image.resize(
        (image_size, image_size),
        Image.Resampling.LANCZOS
    )

    image = np.array(
        image,
        dtype=np.float32
    )

    image = image / 255.0

    image = np.expand_dims(
        image,
        axis=-1
    )

    return image


def process_split(df, image_size=224):
    """
    Convert dataframe into image and label arrays.
    """

    images = []
    labels = []

    for _, row in df.iterrows():

        image = preprocess_image(
            row["path"],
            image_size=image_size
        )

        images.append(image)
        labels.append(row["label"])

    X = np.asarray(images, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)

    return X, y


def build_augmentation():
    """
    Augmentation applied only to training data.
    """

    return tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomTranslation(
            height_factor=0.05,
            width_factor=0.05
        )
    ], name="data_augmentation")


def make_dataset(
    X,
    y,
    training=False,
    augment=True,
    batch_size=32
):
    """
    Create TensorFlow dataset.
    """

    dataset = tf.data.Dataset.from_tensor_slices(
        (X, y)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(X),
            reshuffle_each_iteration=True
        )

    if training and augment:
        augmentation = build_augmentation()

        def apply_augmentation(image, label):
            image = augmentation(
                image,
                training=True
            )
            return image, label

        dataset = dataset.map(
            apply_augmentation,
            num_parallel_calls=tf.data.AUTOTUNE
        )

    dataset = dataset.batch(batch_size)

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


def load_datasets(config):
    """
    Load, verify, split and preprocess the dataset.
    """

    dataset_path = "/content/chest_xray_clean/all"

    manifest_path = (
        "/content/drive/MyDrive/Chest_XRay_Week10/"
        "patient_manifest.csv"
    )

    image_size = config["dataset"].get(
        "image_size", 224
    )

    batch_size = config["training"].get(
        "batch_size", 32
    )

    seed = config["training"].get(
        "seed", 42
    )

    # Load and verify images.
    df = load_records(
        dataset_path,
        manifest_path
    )

    df = clean_data(df)

    # Patient-level splitting.
    train_df, val_df, test_df = split_data(
        df,
        seed=seed
    )

    # Preprocessing.
    X_train, y_train = process_split(
        train_df, image_size
    )

    X_val, y_val = process_split(
        val_df, image_size
    )

    X_test, y_test = process_split(
        test_df, image_size
    )

    # Class weights from training data only.
    class_weights = get_class_weights(train_df)

    # TensorFlow datasets.
    train_ds = make_dataset(
        X_train,
        y_train,
        training=True,
        augment=True,
        batch_size=batch_size
    )

    val_ds = make_dataset(
        X_val,
        y_val,
        training=False,
        augment=False,
        batch_size=batch_size
    )

    test_ds = make_dataset(
        X_test,
        y_test,
        training=False,
        augment=False,
        batch_size=batch_size
    )

    # Save split manifest.
    split_manifest = pd.concat([
        train_df.assign(final_split="train"),
        val_df.assign(final_split="validation"),
        test_df.assign(final_split="test")
    ], ignore_index=True)

    experiment_dir = config["paths"]["experiment_dir"]

    os.makedirs(
        experiment_dir,
        exist_ok=True
    )

    manifest_output = os.path.join(
        experiment_dir,
        f"split_manifest_seed_{seed}.csv"
    )

    split_manifest.to_csv(
        manifest_output,
        index=False
    )

    print("Class weights:", class_weights)
    print("Split manifest saved:", manifest_output)

    return (
        train_ds,
        val_ds,
        test_ds,
        class_weights
    )
