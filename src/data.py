"""Data loading, cleaning, splitting and preprocessing for Chest X-Ray."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

SPLITS = ["train", "val", "test"]
LABEL_MAPPING = {"NORMAL": 0, "PNEUMONIA": 1}
EXTENSIONS = {".jpeg", ".jpg", ".png"}
IMG_SIZE = (224, 224)
SEED = 42
PERSON_PATTERN = r"^person(\d+)(?!\d)"        # person1000_bacteria_2931.jpeg
IM_PATTERN = r"^(?:NORMAL2-)?IM-(\d+)-"       # IM-0115-0001.jpeg, NORMAL2-IM-0427-0001.jpeg
TEST_FOLDS = 9  # test is about 1/9 (11%), close to the original test share
VAL_FOLDS = 5   # validation is about 1/5 of the rest; train gets about 71%
OUTPUT_FILES = ["train_data.npz", "validation_data.npz", "test_data.npz",
                "splits.csv", "preprocessing_config.json", "data.py"]


def find_dataset_root(base):
    """Find the folder holding train/val/test (zips often add an extra level)."""
    base = Path(base)
    candidates = [base] + [p for p in base.rglob("*") if p.is_dir()]
    valid = [p for p in candidates if "__MACOSX" not in p.parts
             and all((p / s / l).is_dir() for s in SPLITS for l in LABEL_MAPPING)]
    if not valid:
        raise FileNotFoundError(f"No train/val/test folders with NORMAL and PNEUMONIA under {base}")
    # The Kaggle zip repeats the dataset in a nested folder: use one copy only.
    return str(min(valid, key=lambda p: (len(p.parts), str(p))))


def load_records(dataset_path):
    """Return one row per image found under split/label folders."""
    root = Path(dataset_path)
    records, skipped = [], []
    for split in SPLITS:
        for label in LABEL_MAPPING:
            folder = root / split / label
            if not folder.exists():
                raise FileNotFoundError(f"Missing folder: {folder}")
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in EXTENSIONS and not path.name.startswith("._"):
                    records.append({"filepath": str(path), "filename": path.name,
                                    "split": split, "label": label})
                else:
                    skipped.append(str(path))
    print("Non-image entries skipped:", len(skipped), skipped[:10])
    if not records:
        raise ValueError(f"No images found in {root}")
    return pd.DataFrame(records)


def validate_images(df):
    """Drop unreadable images and add a SHA-256 hash of each file."""
    hashes, bad = [], []
    for path in df["filepath"]:
        try:
            with Image.open(path) as img:
                if img.format not in ("JPEG", "PNG"):
                    raise ValueError("invalid format")
                img.verify()
            with Image.open(path) as img:
                img.load()  # full decode catches truncated files
            hashes.append(hashlib.sha256(Path(path).read_bytes()).hexdigest())
        except Exception:
            hashes.append(None)
            bad.append(path)
    print("Corrupted or invalid images:", len(bad))
    for path in bad:
        print("  ", path)
    return df.assign(hash=hashes).dropna(subset=["hash"]).reset_index(drop=True)


def extract_patient_id(filename):
    """Read a patient ID from a filename, or return None if it has none."""
    person = re.match(PERSON_PATTERN, filename, re.IGNORECASE)
    if person:
        return f"person-{int(person.group(1))}"
    im = re.match(IM_PATTERN, filename, re.IGNORECASE)
    if im:  # IM-x and NORMAL2-IM-x are grouped together to be safe
        return f"im-{int(im.group(1))}"
    return None


def add_patient_id(df):
    """Add patient_id and encoded_label. Unknown patients are clearly marked."""
    ids = df["filename"].map(extract_patient_id)
    known = ids.notna()
    print("Filenames without a patient ID:", int((~known).sum()))
    for name in df.loc[~known, "filename"].head(10):
        print("  ", name)
    unknown = "unknown:" + df["split"] + "/" + df["label"] + "/" + df["filename"]
    return df.assign(patient_id=ids.where(known, unknown),
                     patient_id_known=known,
                     encoded_label=df["label"].map(LABEL_MAPPING))


def link_duplicate_patients(df):
    """Give one group_id to patient IDs that share an identical image.

    Must run BEFORE remove_duplicates, otherwise the link is lost.
    """
    parent = {p: p for p in df["patient_id"]}

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    for _, ids in df.groupby("hash")["patient_id"]:
        first, *others = sorted(set(ids))
        for other in others:
            a, b = find(first), find(other)
            parent[max(a, b)] = min(a, b)
    groups = df["patient_id"].map(find)
    print("Patient IDs merged because of identical images:",
          df["patient_id"].nunique() - groups.nunique())
    return df.assign(group_id=groups)


def remove_duplicates(df):
    """Remove exact duplicates, keeping one copy of each image."""
    if (df.groupby("hash")["label"].nunique() > 1).any():
        raise ValueError("Identical images with different labels: inspect them")
    order = df.sort_values("filepath")
    removed = order[order.duplicated("hash")]
    print("Duplicates removed per original folder:",
          removed["split"].value_counts().to_dict())
    return order.drop_duplicates("hash").reset_index(drop=True)


def _take_fold(df, n_splits):
    """Split off about 1/n_splits of df, keeping groups whole and classes balanced."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    rest, fold = next(splitter.split(df, df["encoded_label"], df["group_id"]))
    return df.iloc[rest].reset_index(drop=True), df.iloc[fold].reset_index(drop=True)


def split_data(df):
    """Pool all original folders and make a new patient-level 3-way split."""
    df = df.sort_values("filepath").reset_index(drop=True)
    dev, test = _take_fold(df, TEST_FOLDS)
    train, val = _take_fold(dev, VAL_FOLDS)
    return train, val, test


def check_leakage(train, val, test):
    """Compare every pair of splits. Raise ValueError if anything overlaps."""
    pairs = [("Train vs Validation", train, val), ("Train vs Test", train, test),
             ("Validation vs Test", val, test)]
    columns = [("patient_id", "patients"), ("group_id", "linked patient groups"),
               ("hash", "image hashes")]
    results, failures = {}, []
    for pair, a, b in pairs:
        for column, what in columns:
            shared = len(set(a[column]) & set(b[column]))
            results[f"{pair}: {what}"] = shared
            print(f"[{'PASS' if shared == 0 else 'FAIL'}] {pair}: {shared} shared {what}")
            if shared:
                failures.append(f"{pair}: {shared} {what}")
    unknown = sum(int((~d["patient_id_known"]).sum()) for d in (train, val, test))
    print("Images with unknown patient (separation NOT guaranteed for these):", unknown)
    if failures:
        raise ValueError("Data leakage detected -> " + "; ".join(failures))
    return results


def get_class_weights(train):
    """Compute balanced class weights from the training set only."""
    y = train["encoded_label"].to_numpy()
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def preprocess_image(path, image_size=IMG_SIZE):
    """Grayscale, resize, scale to [0, 1] and add a channel axis."""
    with Image.open(path) as img:
        img = img.convert("L").resize(image_size, Image.Resampling.LANCZOS)
        array = np.array(img, dtype=np.float32) / 255.0
    return array[..., np.newaxis]


def process_split(df):
    """Preprocess all images of one split."""
    X = np.stack([preprocess_image(p) for p in df["filepath"]])
    y = df["encoded_label"].to_numpy(dtype=np.int64)
    return X, y


def build_augmentation():
    """Mild random augmentations. Brightness shifts by up to 0.1."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomRotation(7 / 360, fill_mode="constant", seed=SEED),
        tf.keras.layers.RandomTranslation(0.03, 0.03, fill_mode="constant",
                                          seed=SEED + 1),
        tf.keras.layers.RandomBrightness(0.1, value_range=(0.0, 1.0),
                                         seed=SEED + 2),
    ], name="augmentation")


def make_dataset(X, y, training=False, augment=False, batch_size=32):
    """Build a tf.data pipeline. Augmentation only applies when training."""
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if training:
        ds = ds.shuffle(len(X), seed=SEED)
    ds = ds.batch(batch_size)
    if training and augment:
        augmentation = build_augmentation()
        ds = ds.map(lambda a, b: (augmentation(a, training=True), b))
    return ds.prefetch(tf.data.AUTOTUNE)


def save_outputs(output_dir, dataset_path, splits, arrays, class_weights):
    """Delete old outputs, then save arrays, manifest and settings together."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_FILES:  # never leave old files mixed with new ones
        (out / name).unlink(missing_ok=True)
    manifest = []
    for name, df in splits.items():
        X, y = arrays[name]
        assert len(X) == len(y) == len(df), f"{name}: arrays do not match metadata"
        np.savez_compressed(out / f"{name}_data.npz", X=X, y=y)
        relative = [Path(p).relative_to(dataset_path).as_posix() for p in df["filepath"]]
        manifest.append(df.assign(filepath=relative, original_split=df["split"],
                                  split=name, row_in_npz=range(len(df))))
    pd.concat(manifest).to_csv(out / "splits.csv", index=False)
    config = {"label_mapping": LABEL_MAPPING, "class_weights": class_weights,
              "image_size": list(IMG_SIZE), "color_mode": "grayscale",
              "resize": "LANCZOS", "scale": "divide by 255", "seed": SEED,
              "split_method": "StratifiedGroupKFold on filename-derived patient groups",
              "split_sizes": {n: len(d) for n, d in splits.items()},
              "unknown_patient_images": int(sum((~d["patient_id_known"]).sum()
                                                for d in splits.values()))}
    (out / "preprocessing_config.json").write_text(json.dumps(config, indent=2))
