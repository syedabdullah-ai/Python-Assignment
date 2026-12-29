"""Run each Streamlit app's entrypoint with generated uploads.

Requires a Streamlit testing version that supports file upload simulation.
Tests use deterministic stand-in models by default; opt in to the original
weights in the matching virtual environment using the same env vars as the
pure inference smoke tests.
"""

import os
import unittest
from unittest.mock import patch
from contextlib import nullcontext

from test_vision_demos import ROOT, animal, parcel, image_bytes, FakeCNN, FakeBox, FakeYOLO

try:
    import streamlit as st
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipUnless(AppTest is not None and hasattr(AppTest, "file_uploader"),
                     "requires Streamlit AppTest with file uploader support")
class DemoEntrypointTests(unittest.TestCase):
    def setUp(self):
        st.cache_resource.clear()

    def test_animal_upload_predict_rerun_and_replace(self):
        model_context = (nullcontext() if os.environ.get("RUN_ANIMAL_MODEL_SMOKE") == "1"
                         else patch.object(animal, "load_model", return_value=FakeCNN()))
        with model_context:
            at = AppTest.from_file(str(ROOT / "Multi_Animal_Images_Classification_CNN/app.py"),
                                   default_timeout=120).run()
            self.assertFalse(at.exception)
            self.assertTrue(at.button[0].disabled)
            at.file_uploader[0].upload("bad.png", b"invalid file", "image/png").run()
            self.assertTrue(at.error)
            self.assertFalse(at.exception)
            self.assertTrue(at.button[0].disabled)
            at.file_uploader[0].set_value(("synthetic.png", image_bytes(), "image/png")).run()
            self.assertFalse(at.button[0].disabled)
            at.button[0].click().run()
            self.assertFalse(at.exception)
            self.assertFalse(at.error)
            self.assertEqual(at.metric[0].label, "Top predicted class")
            at.run()
            self.assertEqual(at.metric[0].label, "Top predicted class")
            at.file_uploader[0].set_value(("new.png", image_bytes(size=(9, 12)), "image/png")).run()
            self.assertFalse(at.metric)
            at.file_uploader[0].clear().run()
            self.assertTrue(at.button[0].disabled)

    def test_package_upload_predict_persistence_and_settings(self):
        model_context = (nullcontext() if os.environ.get("RUN_PARCEL_MODEL_SMOKE") == "1"
                         else patch.object(parcel, "load_model", return_value=FakeYOLO([FakeBox()])))
        with model_context:
            at = AppTest.from_file(str(ROOT / "Package_Detection_CNN/app.py"),
                                   default_timeout=120).run()
            self.assertFalse(at.exception)
            self.assertTrue(at.button[0].disabled)
            at.file_uploader[0].upload("bad.png", b"invalid file", "image/png").run()
            self.assertTrue(at.error)
            self.assertFalse(at.exception)
            self.assertTrue(at.button[0].disabled)
            at.file_uploader[0].set_value(("synthetic.png", image_bytes(), "image/png")).run()
            self.assertFalse(at.button[0].disabled)
            at.button[0].click().run()
            self.assertFalse(at.error)
            self.assertFalse(at.exception)
            self.assertIn("Detected objects", [metric.label for metric in at.metric])
            self.assertTrue(at.get("download_button"))
            at.run()
            self.assertIn("Detected objects", [metric.label for metric in at.metric])
            self.assertTrue(at.get("download_button"))
            at.slider[0].set_value(0.75).run()
            self.assertNotIn("Detected objects", [metric.label for metric in at.metric])
            self.assertFalse(at.get("download_button"))
            at.button[0].click().run()
            self.assertIn("Detected objects", [metric.label for metric in at.metric])
            at.file_uploader[0].clear().run()
            self.assertNotIn("Detected objects", [metric.label for metric in at.metric])
            self.assertTrue(at.button[0].disabled)


if __name__ == "__main__":
    unittest.main()
