"""Image validation and inference for the saved five-class CNN."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

CLASS_NAMES = ("cat", "cow", "deer", "dog", "lion")
MODEL_PATH = Path(__file__).resolve().parent / "convert_from_scratch_with_augmentation.keras"
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 20_000_000


def decode_image(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Choose a non-empty image no larger than 20 MB.")
    try:
        with Image.open(BytesIO(data)) as opened:
            if opened.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Choose a JPG, PNG or WEBP image.")
            if opened.width * opened.height > MAX_PIXELS:
                raise ValueError("Choose an image smaller than 20 megapixels.")
            return ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("This file could not be decoded. Try another image.") from error


def load_model(path=MODEL_PATH):
    if not Path(path).is_file():
        raise FileNotFoundError("Saved .keras model is missing beside the app.")
    from tensorflow.keras.models import load_model as load_keras_model

    model = load_keras_model(path, compile=False, safe_mode=True)
    validate_model(model)
    return model


def validate_model(model):
    input_shape = tuple(model.input_shape)
    output_shape = tuple(model.output_shape)
    if len(input_shape) != 4 or input_shape[-1] != 3:
        raise ValueError("The model must accept batched RGB images.")
    if len(output_shape) != 2 or output_shape[-1] != len(CLASS_NAMES):
        raise ValueError("The model output must match the five trained classes.")
    if not input_shape[1] or not input_shape[2]:
        raise ValueError("The saved model must specify the image height and width.")
    return int(input_shape[1]), int(input_shape[2])


def predict_scores(model, image):
    height, width = validate_model(model)
    # Training used image_dataset_from_directory and a Rescaling layer inside
    # the saved CNN. Keep raw 0–255 RGB inputs and don't normalize them again.
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
    scores = np.asarray(model(batch, training=False), dtype=np.float64)
    if scores.shape != (1, len(CLASS_NAMES)):
        raise ValueError("The model returned an unexpected prediction shape.")
    scores = scores[0]
    if not np.all(np.isfinite(scores)) or np.any(scores < 0) or not np.isclose(
        scores.sum(), 1.0, atol=0.01
    ):
        raise ValueError("The saved softmax model returned invalid scores.")
    return scores / scores.sum()
