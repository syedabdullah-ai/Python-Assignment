"""PackageVision AI — image inspection, powered by the original saved YOLO11n."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
from threading import Lock

import pandas as pd
import streamlit as st
from PIL import Image

from demo_image import build_demo_image
from parcel_inference import MODEL_PATH, decode_image, detect, load_model

st.set_page_config(page_title="PackageVision AI | Inspection Studio", page_icon="📦", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
header[data-testid="stHeader"] { background:#0c1627; color:#d8e6f1; }
header[data-testid="stHeader"] button { color:#d8e6f1; }
.stApp { background: radial-gradient(ellipse at 85% 0%, #102f43 0%, #0b1627 43%, #080f1d 100%); }
.stMain .block-container { max-width: 1420px; padding: 1.7rem clamp(1rem, 3vw, 3rem) 3rem; }
.stMain h1,.stMain h2,.stMain h3,.stMain h4 { color:#eff6ff; letter-spacing:-.035em; }
.stMain p,.stMain label,.stMain [data-testid="stCaptionContainer"] { color:#cbd5e1; }
.stMain [data-testid="stVerticalBlockBorderWrapper"] { border-color:#29445b; background:#102032b3; border-radius:18px; }
.stMain button[kind=primary] { background:#62dadd; border-color:#62dadd; color:#092632; font-weight:700; }
.stMain button[kind=secondary] { border-color:#46617b; color:#bbd7e4;background:#16293a; }
.stMain button[kind=secondary] p { color:#cde4f0; }
.stMain button[kind=primary] p { color:#092632; }
.stMain [data-testid="stMetric"] { border:1px solid #29445b; padding:.8rem 1rem; border-radius:15px; background:#102235; }
.stMain [data-testid="stMetricValue"] { color:#e1faff; }
.stMain [data-testid="stMetricLabel"] p { color:#b7c9dc; }
.stMain [data-testid="stImage"] img { border-radius:10px; border:1px solid #2d465c; }
.stMain [data-testid="stFileUploaderDropzone"] { border:1px dashed #55738d; border-radius:13px; }
.stMain [data-testid="stCaptionContainer"] p { color:#a7bbcd !important; }
.stMain [data-testid="stAlertContainer"] { background:#1d3346 !important; color:#e8f4ff !important; border:1px solid #45637a; border-radius:12px; }
.stMain [data-testid="stAlertContainer"] p { color:#e8f4ff !important; }
.stMain [data-testid="stExpander"] summary {background:#15283b; color:#e2f0fb; border-radius:8px; }
.stMain [data-testid="stExpander"] summary p {color:#d1e3f1 !important; }
.stMain [data-testid="stTabs"] button[role="tab"] { color:#b9c8da; }
.stMain [data-testid="stTabs"] button[aria-selected="true"] { color:#64e3ee; }
.pv-hero { position:relative; padding: clamp(1.35rem,3vw,2.3rem); border:1px solid #33566b; border-radius:22px;
           background:linear-gradient(120deg,#111d35 4%,#12323f 97%); box-shadow:0 12px 40px #0004; overflow:hidden; }
.pv-brand { display:flex; align-items:center; gap:.7rem; color:#8de8ed; font-weight:750; text-transform:uppercase; font-size:.72rem; letter-spacing:.17em; }
.pv-logo { width:40px; height:40px; display:inline-flex; align-items:center; justify-content:center; border-radius:11px;
           background:#164d60; color:#72e8ee; font-size:1.35rem; border:1px solid #347886; flex-shrink:0; }
.pv-hero h1 { font-size:clamp(1.8rem,4vw,3.1rem); color:#f4f8fb; margin:1rem 0 .25rem; line-height:1.05; letter-spacing:-.045em; }
.pv-hero p { color:#c9d7e2; margin:.6rem 0 1rem; max-width:45rem; line-height:1.6; }
.pv-tags { display:flex; gap:.5rem; flex-wrap:wrap; }
.pv-tag { border:1px solid #416176; background:#162b3d; border-radius:40px; padding:.28rem .65rem; color:#bbd8ed; font-size:.78rem; }
.pv-tag.active { background:#0d443e; color:#8bedda; border-color:#307971; }
.pv-step { font-size:.7rem; color:#61e2e9; letter-spacing:.15em; font-weight:750; text-transform:uppercase; margin:0 0 .4rem; }
.pv-empty { padding:2.5rem 1rem; text-align:center; border:1px dashed #3e5c73; border-radius:14px; background:#0c1b2b; color:#b7cce0; min-height:13rem; }
.pv-empty strong { display:block; color:#d5edf8; margin:.65rem; font-size:1.12rem; }
@media(max-width:720px) {
  .stMain [data-testid="stHorizontalBlock"] { flex-wrap:wrap; gap:.8rem; }
  .stMain [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { flex: 1 1 100% !important;width:100% !important;min-width:0!important; }
  .stMain [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stMetric"]) > [data-testid="stColumn"] { flex:1 1 calc(50% - .5rem) !important; width:calc(50% - .5rem)!important; }
  .pv-hero { padding:1.1rem; }
  .stMain .block-container { padding-top:1rem; }
}
</style>
<div class="pv-hero">
  <div class="pv-brand"><span class="pv-logo">⬡</span> PackageVision / AI Lab</div>
  <h1>Package Detection Studio</h1>
  <p>Analyze parcel photos, identify the four classes learned by the detector, inspect confidence and bounding boxes, and export a review report.</p>
  <div class="pv-tags"><span class="pv-tag active">YOLO11n · Original trained weights</span><span class="pv-tag">Computer vision</span><span class="pv-tag">Manual review</span></div>
</div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def cached_model():
    return load_model(), Lock()

@st.cache_data(show_spinner=False)
def demo_bytes():
    buffer = BytesIO()
    build_demo_image().save(buffer, format="PNG")
    return buffer.getvalue()

with st.sidebar:
    st.subheader("Detection settings")
    if MODEL_PATH.is_file():
        st.caption("Saved model file found. Loaded on first analysis.")
    else:
        st.error("Place the original best.pt beside app.py.")
    confidence = st.slider("Confidence threshold", 0.10, 0.95, 0.35, 0.05,
                           help="Higher values filter weaker detections; they are not overall model accuracy.")
    iou = st.slider("IoU threshold", 0.10, 0.90, 0.45, 0.05,
                    help="Suppress overlapping predictions.")
    image_size = st.select_slider("Inference image size", [320, 416, 512, 640, 768, 960], value=640)
    st.divider()
    st.caption("Four trained classes · 30 reported training epochs · CPU supported.")
    st.caption("Upload only images you are permitted to use. Results stay in this session; no external AI API or shared image database.")

st.caption("MODEL EVALUATION • Historical notebook validation on 240 images, not live accuracy")
for col, label, value in zip(st.columns(4), ("mAP @ 0.5", "mAP @ 0.5:0.95", "Precision", "Recall"),
                             ("94.7%", "85.1%", "94.1%", "89.3%")):
    col.metric(label, value)
tab_detect, tab_classes, tab_about = st.tabs(["Inspection workspace", "Class guide", "Model evidence"])

with tab_detect:
    left, right = st.columns(2, gap="large")
    image = None
    signature = None
    with left:
        with st.container(border=True):
            st.markdown('<div class="pv-step">01 / Input</div>', unsafe_allow_html=True)
            st.subheader("1. Upload an image")
            mode = st.radio("Image source", ["Upload", "Built-in sample"], horizontal=True,
                            help="The built-in sample is original synthetic artwork, not part of the training dataset.")
            if mode == "Upload":
                upload = st.file_uploader("Package image", type=["jpg", "jpeg", "png", "webp"],
                                          key=f"upload_{st.session_state.get('upload_key', 0)}")
                raw = upload.getvalue() if upload is not None else None
            else:
                raw = demo_bytes()
                st.caption("Original illustration of a damaged carton for demonstration only; not a validation image.")
            if raw is not None:
                try:
                    image = decode_image(raw)
                    signature = (sha256(raw).hexdigest(), confidence, iou, image_size)
                except ValueError as error:
                    st.error(str(error))
            if image is not None:
                preview = image.copy()
                preview.thumbnail((900, 900))
                st.image(preview, caption=f"Source image · {image.width} × {image.height}px", width="stretch")
                st.caption(f"Confidence {confidence:.0%} · IoU {iou:.0%} · Size {image_size}px")
            else:
                st.markdown('<div class="pv-empty"><span>⬡</span><strong>Ready for inspection</strong>Upload JPG, PNG or WEBP, or choose the built-in sample.<br>Up to 20 MB / 20 megapixels.</div>', unsafe_allow_html=True)
            run_col, clear_col = st.columns([3, 1])
            run = run_col.button("Analyze image", type="primary", width="stretch",
                                 disabled=image is None or not MODEL_PATH.is_file())
            if clear_col.button("Clear", width="stretch", help="Clear upload and inspection results."):
                st.session_state["upload_key"] = st.session_state.get("upload_key", 0) + 1
                st.session_state.pop("parcel_result", None)
                st.session_state.pop("parcel_signature", None)
                st.rerun()
    previous_signature = st.session_state.get("parcel_signature")
    changed = previous_signature is not None and previous_signature != signature
    if previous_signature != signature:
        st.session_state["parcel_signature"] = signature
        st.session_state.pop("parcel_result", None)
    with right:
        with st.container(border=True):
            st.markdown('<div class="pv-step">02 / Analysis</div>', unsafe_allow_html=True)
            st.subheader("2. Inspection results")
            if run and image is not None:
                st.session_state.pop("parcel_result", None)
                try:
                    with st.spinner("Loading YOLO11n and inspecting the image…"):
                        model, lock = cached_model()
                        with lock:
                            result = detect(model, image, confidence=confidence, iou=iou, image_size=image_size)
                    st.session_state["parcel_result"] = result
                except (ImportError, FileNotFoundError) as error:
                    st.error(f"Model unavailable: {error}")
                    st.caption("Install the requirements and keep best.pt beside app.py.")
                except Exception:
                    st.error("The detector could not inspect this image. Check model and dependency compatibility.")
            saved = st.session_state.get("parcel_result")
            if saved is not None:
                rows = saved["rows"]
                counts = Counter(row["Detected class"] for row in rows)
                highest = max((row["Confidence (%)"] for row in rows), default=None)
                flagged = sum(counts[label] for label in ("Box_broken", "Open_package"))
                with Image.open(BytesIO(saved["png"])) as annotated:
                    preview = annotated.copy()
                    preview.thumbnail((900, 900))
                    st.image(preview, caption="Model-annotated output · confidence scores are not accuracy", width="stretch")
                stats = st.columns(3)
                stats[0].metric("Detected objects", len(rows))
                stats[1].metric("Review flags", flagged)
                stats[2].metric("Inference time", f'{saved["elapsed"]:.2f}s')
                if rows:
                    if flagged:
                        st.warning(f"{flagged} predicted broken/open class instance(s). Review the highlighted region(s) manually.")
                    else:
                        st.info("No broken/open label passed this threshold. This does not prove the parcels are undamaged.")
                    st.caption(f"Highest detection confidence: {highest:.1f}% · not accuracy")
                    with st.expander("Detection records and class counts", expanded=True):
                        frame = pd.DataFrame(rows)
                        st.dataframe(frame, width="stretch", hide_index=True)
                        st.table(pd.DataFrame(list(counts.items()), columns=["Detected class", "Count"]))
                    st.download_button("Download detection CSV", data=frame.to_csv(index=False).encode("utf-8"),
                                       file_name="package_detections.csv", mime="text/csv", width="stretch")
                else:
                    st.info("No object passed the selected confidence threshold. Try a clearer photo or a lower threshold. This does not prove no damage.")
                st.download_button("Download annotated PNG", data=saved["png"], file_name="package_detection.png",
                                   mime="image/png", width="stretch")
            elif changed and image is not None:
                st.info("Image or settings changed. Analyze again to refresh the results.")
            else:
                st.markdown('<div class="pv-empty"><span>◎</span><strong>Awaiting analysis</strong>The original model will draw boxes here, show predicted labels and prepare your export.</div>', unsafe_allow_html=True)
    st.caption("Results are session-scoped. No permanent uploads or shared result storage. Model predictions support—not replace—manual inspection.")

with tab_classes:
    st.subheader("What the trained model identifies")
    for col, (name, description) in zip(st.columns(4), [
        ("Box", "A box according to the dataset labels."),
        ("Box_broken", "A box labeled as broken/damaged."),
        ("Open_package", "A package that appears open."),
        ("Package", "A package according to the dataset labels."),
    ]):
        with col:
            with st.container(border=True):
                st.write(f"**{name}**")
                st.caption(description)
    st.info("Labels reflect the training dataset. They are not an independent proof of parcel condition.")

with tab_about:
    st.subheader("Model evidence and limits")
    st.write("The original notebook fine-tunes YOLO11n for 30 epochs. The saved validation metrics reported on 240 images are shown above; these are not independently recalculated held-out results and are not per-image confidence.")
    st.write("The original best.pt artifact is used for inference. The app does not load or distribute the private/undefined-license Roboflow training dataset.")
    st.write("Lighting, angle, occlusion, and unfamiliar parcel types can affect predictions. Inspect every important flagged parcel manually.")
st.divider()
st.caption("PackageVision AI · Educational computer vision by Syed Muhammad Abdullah.")
