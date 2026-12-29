"""Input checks and conversion for the original saved package detector."""

from io import BytesIO
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_PATH = Path(__file__).resolve().parent / "best.pt"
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
        raise FileNotFoundError("best.pt was not found beside app.py.")
    # Keep the local inference demo offline by default (no hub or telemetry).
    os.environ.setdefault("YOLO_OFFLINE", "true")
    from ultralytics import YOLO

    # Only load the checked-in project weights; never accept an uploaded model.
    return YOLO(str(path))


def detect(model, image, *, confidence, iou, image_size):
    start = perf_counter()
    results = model.predict(source=image, conf=confidence, iou=iou, imgsz=image_size, verbose=False)
    elapsed = perf_counter() - start
    if len(results) != 1:
        raise ValueError("The detector returned an unexpected number of results.")
    result = results[0]
    # Ultralytics plots in BGR; convert to RGB before display and PNG export.
    annotated = Image.fromarray(np.ascontiguousarray(result.plot()[:, :, ::-1]))
    buffer = BytesIO()
    annotated.save(buffer, format="PNG")
    rows = []
    for box in result.boxes if result.boxes is not None else ():
        cls_id = int(box.cls[0].item())
        score = float(box.conf[0].item())
        label = result.names[cls_id]
        x1, y1, x2, y2 = (round(float(v), 1) for v in box.xyxy[0].tolist())
        rows.append({
            "Detected class": label, "Confidence (%)": round(score * 100, 1),
            "X1": x1, "Y1": y1, "X2": x2, "Y2": y2,
        })
    return {"png": buffer.getvalue(), "rows": rows, "elapsed": elapsed}
