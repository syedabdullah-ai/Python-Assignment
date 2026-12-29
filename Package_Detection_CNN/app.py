"""Streamlit studio for the original parcel-condition YOLO model."""

import hashlib
from threading import Lock
from io import BytesIO

import pandas as pd
import streamlit as st
from PIL import Image

from parcel_inference import MODEL_PATH, decode_image, detect, load_model

st.set_page_config(page_title="PackageVision AI | Package Detection", page_icon="📦", layout="wide")
st.markdown("""
<style>
.block-container { max-width: 1300px; padding-top: 2rem; padding-bottom: 3rem; }
.hero { padding: clamp(1.3rem, 3vw, 2.5rem); border: 1px solid #40516d;
        border-radius: 22px; background: linear-gradient(120deg, #172c42, #153932);
        color: #f8fafc; margin-bottom: 1.5rem; }
.hero h1 { color: #fff; margin: .3rem 0 .5rem; font-size: clamp(2rem, 4vw, 3rem); }
.hero p { color: #d9e8e8; line-height: 1.55; margin: 0; max-width: 46rem; }
.hero .eyebrow { color: #82ebc8; text-transform: uppercase; letter-spacing: .15em;
                 font-size: .78rem; font-weight: 700; }
</style>
<div class="hero">
  <div class="eyebrow">Computer vision · Smart inspection</div>
  <h1>Package Detection Studio</h1>
  <p>Inspect parcel conditions with the trained YOLO11n model. Tune the detection threshold, view
  annotated packages, and export results for manual review.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def cached_model():
    return load_model(), Lock()


with st.sidebar:
    st.subheader("Detection settings")
    if MODEL_PATH.is_file():
        st.caption("Saved model file found. Loaded when Analyze is pressed.")
    else:
        st.error("Place the saved best.pt file beside app.py.")
    confidence = st.slider("Confidence threshold", 0.10, 0.95, 0.35, 0.05,
                           help="Higher values filter out weaker detections.")
    iou = st.slider("IoU threshold", 0.10, 0.90, 0.45, 0.05,
                    help="Controls suppression of overlapping predicted boxes.")
    image_size = st.select_slider("Inference image size", options=[320, 416, 512, 640, 768, 960], value=640)
    st.divider()
    st.caption("YOLO11n · Four package classes · 30 reported training epochs.")

st.caption("Original notebook validation metrics · not live prediction accuracy")
with st.container(border=True):
    for col, label, value in zip(st.columns(4), ("mAP @ 0.5", "mAP @ 0.5:0.95", "Precision", "Recall"),
                                 ("94.7%", "85.1%", "94.1%", "89.3%")):
        col.metric(label, value)

tab_detect, tab_classes, tab_about = st.tabs(["Detect packages", "Class guide", "About project"])
with tab_detect:
    image = None
    signature = None
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.subheader("1. Upload an image")
            st.caption("JPG, PNG or WEBP · up to 20 MB and 20 megapixels")
            upload = st.file_uploader("Package image", type=["jpg", "jpeg", "png", "webp"])
            if upload is not None:
                raw = upload.getvalue()
                try:
                    image = decode_image(raw)
                    signature = (hashlib.sha256(raw).hexdigest(), confidence, iou, image_size)
                except ValueError as error:
                    st.error(str(error))
            if image is not None:
                preview = image.copy()
                preview.thumbnail((900, 900))
                st.image(preview, caption=f"{image.width} × {image.height} pixels", width="stretch")
            else:
                st.info("Choose an image of one or more parcels.")
            run = st.button("Analyze image", type="primary", width="stretch",
                            disabled=image is None or not MODEL_PATH.is_file())

    # Downloading or switching tabs cannot erase completed results. New images
    # and changed settings explicitly invalidate them instead of showing stale boxes.
    previous_signature = st.session_state.get("parcel_signature")
    changed = previous_signature is not None and previous_signature != signature
    if previous_signature != signature:
        st.session_state["parcel_signature"] = signature
        st.session_state.pop("parcel_result", None)
    with right:
        with st.container(border=True):
            st.subheader("2. Inspection results")
            if run and image is not None:
                st.session_state.pop("parcel_result", None)
                try:
                    with st.spinner("Loading detector and inspecting the image…"):
                        model, lock = cached_model()
                        with lock:
                            result = detect(model, image, confidence=confidence, iou=iou, image_size=image_size)
                    st.session_state["parcel_result"] = result
                except (ImportError, FileNotFoundError) as error:
                    st.error(f"Model unavailable: {error}")
                    st.caption("Install the requirements and keep best.pt beside app.py.")
                except Exception:
                    st.error("The saved detector could not inspect this image. Check that the weights and dependencies are compatible.")
            saved = st.session_state.get("parcel_result")
            if saved is not None:
                with Image.open(BytesIO(saved["png"])) as annotated:
                    preview = annotated.copy()
                    preview.thumbnail((900, 900))
                    st.image(preview, caption="Annotated output", width="stretch")
                first, second = st.columns(2)
                first.metric("Detected objects", len(saved["rows"]))
                second.metric("Inference time", f'{saved["elapsed"]:.2f}s')
                if saved["rows"]:
                    frame = pd.DataFrame(saved["rows"])
                    st.dataframe(frame, width="stretch", hide_index=True)
                    st.download_button("Download detection CSV", data=frame.to_csv(index=False).encode("utf-8"),
                                       file_name="package_detections.csv", mime="text/csv", width="stretch")
                else:
                    st.info("No object passed the selected confidence threshold. This does not prove there is no damage.")
                st.download_button("Download annotated PNG", data=saved["png"], file_name="package_detection.png",
                                   mime="image/png", width="stretch")
            elif changed and image is not None:
                st.info("Image or settings changed. Analyze again to refresh the results.")
            else:
                st.info("The annotated image, detections and export options will appear after analysis.")

with tab_classes:
    st.subheader("What the trained model identifies")
    class_info = [
        ("Box", "A package or box in its regular state."),
        ("Box_broken", "A box showing visible damage or breakage."),
        ("Open_package", "A package that appears open."),
        ("Package", "A package identified by the trained dataset."),
    ]
    for col, (name, description) in zip(st.columns(4), class_info):
        with col:
            with st.container(border=True):
                st.write(f"**{name}**")
                st.caption(description)
    st.info("Treat detections as decision support; verify ambiguous and important cases manually.")

with tab_about:
    st.subheader("About this project")
    st.write("The original notebook fine-tunes YOLO11n on a custom parcel dataset for 30 epochs.")
    st.write("Upload an image → choose thresholds → run detection → review labels → export results.")
    st.caption("The four displayed numbers are the notebook's validation results, not independently recalculated metrics. Predictions depend on the bundled weights and uploaded image.")

st.divider()
st.caption("PackageVision AI · Educational parcel inspection with the original saved model.")
