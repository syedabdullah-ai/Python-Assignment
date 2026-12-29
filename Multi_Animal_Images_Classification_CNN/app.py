"""Streamlit interface for the saved five-species CNN."""

import hashlib
from threading import Lock

import numpy as np
import streamlit as st

from animal_inference import CLASS_NAMES, MODEL_PATH, decode_image, load_model, predict_scores

st.set_page_config(page_title="Animal Classification CNN", page_icon="🐾", layout="wide")
st.markdown("""
<style>
.block-container { max-width: 1120px; padding-top: 2rem; padding-bottom: 3rem; }
.hero { padding: clamp(1.3rem, 3vw, 2.5rem); border: 1px solid #40516d;
        border-radius: 22px; background: linear-gradient(120deg, #172c42, #153932);
        color: #f8fafc; margin-bottom: 1.5rem; }
.hero h1 { color: #fff; margin: .3rem 0 .5rem; font-size: clamp(2rem, 4vw, 3rem); }
.hero p { color: #d9e8e8; line-height: 1.55; margin: 0; max-width: 44rem; }
.hero .eyebrow { color: #82ebc8; text-transform: uppercase; letter-spacing: .15em;
                 font-size: .78rem; font-weight: 700; }
</style>
<div class="hero">
  <div class="eyebrow">Computer vision · Five animal classes</div>
  <h1>Animal Classification CNN</h1>
  <p>Explore how the trained model identifies a cat, cow, deer, dog or lion. Inspect the
  complete distribution of model scores, rather than relying on one label.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def cached_model():
    return load_model(), Lock()


with st.sidebar:
    st.subheader("Model guide")
    st.write("The saved CNN uses RGB images and a softmax output.")
    st.caption("Animal classes")
    st.write(" · ".join(name.title() for name in CLASS_NAMES))
    if MODEL_PATH.is_file():
        st.caption("Saved model file found. Loaded on the first prediction.")
    else:
        st.error("The saved .keras model file is missing.")
    st.divider()
    st.caption("Educational demo — scores are not calibrated probabilities or guarantees.")

left, right = st.columns(2, gap="large")
image = None
signature = None
with left:
    with st.container(border=True):
        st.subheader("1. Upload an image")
        st.caption("JPG, PNG or WEBP · up to 20 MB and 20 megapixels")
        upload = st.file_uploader("Animal image", type=["jpg", "jpeg", "png", "webp"])
        if upload is not None:
            raw = upload.getvalue()
            try:
                image = decode_image(raw)
                signature = hashlib.sha256(raw).hexdigest()
            except ValueError as error:
                st.error(str(error))
        if image is not None:
            preview = image.copy()
            preview.thumbnail((900, 900))
            st.image(preview, caption=f"{image.width} × {image.height} pixels", width="stretch")
        else:
            st.info("Choose an image of one of the five supported animal classes.")
        run = st.button("Classify animal", type="primary", width="stretch",
                        disabled=image is None or not MODEL_PATH.is_file())

# Bind results to this exact upload. Reruns keep the previous prediction but
# never display a prediction from a different/removed image.
if st.session_state.get("animal_signature") != signature:
    st.session_state["animal_signature"] = signature
    st.session_state.pop("animal_scores", None)

with right:
    with st.container(border=True):
        st.subheader("2. Examine the prediction")
        if run and image is not None:
            st.session_state.pop("animal_scores", None)
            try:
                with st.spinner("Loading CNN and classifying the image…"):
                    model, lock = cached_model()
                    with lock:
                        scores = predict_scores(model, image)
                st.session_state["animal_scores"] = scores.tolist()
            except (ImportError, FileNotFoundError) as error:
                st.error(f"Model unavailable: {error}")
                st.caption("Install the requirements and keep the saved model beside app.py.")
            except Exception:
                st.error("The saved model could not classify this image. Check model and dependency compatibility.")
        saved = st.session_state.get("animal_scores")
        if saved is not None:
            scores = np.asarray(saved)
            best = int(np.argmax(scores))
            class_col, score_col = st.columns(2)
            class_col.metric("Top predicted class", CLASS_NAMES[best].title())
            score_col.metric("Model score", f"{scores[best]:.1%}")
            st.caption("All model scores (sorted)")
            for index in np.argsort(scores)[::-1]:
                st.write(f"**{CLASS_NAMES[index].title()}** · {scores[index]:.1%}")
                st.progress(float(scores[index]))
            st.info("The network always chooses among these five classes. An unfamiliar/non-animal image can still receive a high score.")
        else:
            st.info("Your prediction and all five model scores will appear here.")

st.divider()
st.caption("Animal Classification CNN · The original trained model is used without retraining.")
