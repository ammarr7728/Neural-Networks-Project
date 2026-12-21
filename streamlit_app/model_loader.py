from pathlib import Path
import urllib.request
import shutil
import tensorflow as tf

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "model_C.keras"
)

MODEL_URL = (
    "https://github.com/ammarr7728/"
    "Neural-Networks-Project/releases/download/"
    "v1.0/model_C.keras"
)


def load_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        temp_path = MODEL_PATH.with_suffix(".tmp")

        with urllib.request.urlopen(MODEL_URL) as response:
            with open(temp_path, "wb") as file:
                shutil.copyfileobj(response, file)

        temp_path.replace(MODEL_PATH)

    return tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "preprocess_input":
                tf.keras.applications.vgg16.preprocess_input
        },
        compile=False,
        safe_mode=False
    )
