import numpy as np
from PIL import Image

IMAGE_SIZE = (224, 224)


def preprocess_image(image):
    image = image.convert("L")
    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.LANCZOS
    )
    array = np.asarray(
        image, dtype=np.float16
    ) / np.float16(255.0)

    return array[..., np.newaxis]
