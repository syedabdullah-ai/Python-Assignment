"""Deterministic regression checks; no network, training data or API calls."""

from io import BytesIO
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "Multi_Animal_Images_Classification_CNN"),
    str(ROOT / "Package_Detection_CNN"),
]
import animal_inference as animal
import parcel_inference as parcel


def image_bytes(fmt="PNG", size=(12, 9)):
    stream = BytesIO()
    Image.new("RGB", size, (19, 42, 80)).save(stream, format=fmt)
    return stream.getvalue()


class InputTests(unittest.TestCase):
    def test_valid_rgb_for_both_apps(self):
        for app in (animal, parcel):
            with self.subTest(app=app.__name__):
                decoded = app.decode_image(image_bytes())
                self.assertEqual(decoded.mode, "RGB")
                self.assertEqual(decoded.size, (12, 9))
                self.assertEqual(decoded.getpixel((0, 0)), (19, 42, 80))

    def test_invalid_image_for_both_apps(self):
        for app in (animal, parcel):
            for data in (b"", b"not an image", image_bytes("BMP")):
                with self.subTest(app=app.__name__, data=data[:5]), self.assertRaises(ValueError):
                    app.decode_image(data)

    def test_limits_for_both_apps(self):
        for app in (animal, parcel):
            with self.subTest(app=app.__name__):
                data = image_bytes()
                with patch.object(app, "MAX_BYTES", 5), self.assertRaisesRegex(ValueError, "20 MB"):
                    app.decode_image(data)
                with patch.object(app, "MAX_PIXELS", 10), self.assertRaisesRegex(ValueError, "megapixels"):
                    app.decode_image(data)

    def test_exif_orientation(self):
        stream = BytesIO()
        image = Image.new("RGB", (12, 9))
        exif = image.getexif()
        exif[274] = 6
        image.save(stream, "JPEG", exif=exif)
        for app in (animal, parcel):
            with self.subTest(app=app.__name__):
                self.assertEqual(app.decode_image(stream.getvalue()).size, (9, 12))


class FakeCNN:
    input_shape = (None, 8, 12, 3)
    output_shape = (None, 5)

    def __init__(self, outputs=None):
        self.outputs = np.asarray(outputs if outputs is not None else [[0.05, 0.10, 0.70, 0.10, 0.05]])
        self.batch = None

    def __call__(self, batch, *, training):
        self.batch = batch
        if training:
            raise AssertionError("Inference must not use training mode.")
        return self.outputs


class AnimalTests(unittest.TestCase):
    def test_prediction_keeps_raw_pixels_and_model_class_order(self):
        model = FakeCNN()
        scores = animal.predict_scores(model, Image.new("RGB", (3, 5), (200, 100, 60)))
        self.assertEqual(model.batch.shape, (1, 8, 12, 3))
        self.assertEqual(model.batch.dtype, np.float32)
        self.assertEqual(model.batch[0, 0, 0].tolist(), [200.0, 100.0, 60.0])
        self.assertAlmostEqual(float(scores.sum()), 1.0)
        self.assertEqual(animal.CLASS_NAMES[np.argmax(scores)], "deer")

    def test_reject_invalid_score_outputs(self):
        bad = [
            [[0.1, 0.2]], [[np.nan, 0.25, 0.25, 0.25, 0.25]],
            [[-0.1, 0.1, 0.3, 0.3, 0.4]], [[1, 1, 1, 1, 1]],
        ]
        for output in bad:
            with self.subTest(output=output), self.assertRaises(ValueError):
                animal.predict_scores(FakeCNN(output), Image.new("RGB", (3, 3)))

    def test_reject_unexpected_model_shape(self):
        model = FakeCNN()
        model.output_shape = (None, 3)
        with self.assertRaises(ValueError):
            animal.validate_model(model)

    @unittest.skipUnless(os.environ.get("RUN_ANIMAL_MODEL_SMOKE") == "1", "opt-in TensorFlow model smoke")
    def test_actual_bundled_keras_model(self):
        model = animal.load_model()
        scores = animal.predict_scores(model, Image.new("RGB", (129, 73), (45, 95, 153)))
        self.assertEqual(scores.shape, (5,))
        self.assertTrue(np.isfinite(scores).all())
        self.assertAlmostEqual(float(scores.sum()), 1.0)


class FakeBox:
    cls = np.array([1])
    conf = np.array([0.84])
    xyxy = np.array([[0.1, 0.2, 4.0, 5.0]])


class FakeResult:
    names = {1: "Box_broken"}

    def __init__(self, boxes):
        self.boxes = boxes

    def plot(self):
        # BGR: red in the exported RGB image
        return np.tile(np.array([0, 0, 255], dtype=np.uint8), (4, 6, 1))


class FakeYOLO:
    def __init__(self, boxes):
        self.boxes = boxes
        self.args = None

    def predict(self, **kwargs):
        self.args = kwargs
        return [FakeResult(self.boxes)]


class ParcelTests(unittest.TestCase):
    def test_detection_export_color_and_settings(self):
        model = FakeYOLO([FakeBox()])
        data = parcel.detect(model, Image.new("RGB", (6, 4)), confidence=0.6, iou=0.5, image_size=320)
        self.assertEqual(model.args["conf"], 0.6)
        self.assertEqual(model.args["iou"], 0.5)
        self.assertEqual(model.args["imgsz"], 320)
        self.assertEqual(data["rows"][0]["Confidence (%)"], 84.0)
        self.assertEqual(data["rows"][0]["Detected class"], "Box_broken")
        with Image.open(BytesIO(data["png"])) as image:
            self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))

    def test_empty_detection_still_has_png(self):
        for boxes in ([], None):
            with self.subTest(boxes=boxes):
                data = parcel.detect(FakeYOLO(boxes), Image.new("RGB", (6, 4)), confidence=0.9, iou=0.5, image_size=320)
                self.assertEqual(data["rows"], [])
                self.assertTrue(data["png"].startswith(b"\x89PNG"))

    @unittest.skipUnless(os.environ.get("RUN_PARCEL_MODEL_SMOKE") == "1", "opt-in YOLO model smoke")
    def test_actual_bundled_yolo_model(self):
        model = parcel.load_model()
        data = parcel.detect(model, Image.new("RGB", (128, 96), "gray"),
                             confidence=0.35, iou=0.45, image_size=320)
        self.assertTrue(data["png"].startswith(b"\x89PNG"))
        self.assertIsInstance(data["rows"], list)


if __name__ == "__main__":
    unittest.main()
