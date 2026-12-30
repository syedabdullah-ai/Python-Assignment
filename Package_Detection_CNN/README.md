# Package Detection Studio

A Streamlit parcel-condition inspection interface using the project's original YOLO11n `best.pt` weights (30 training epochs reported in the notebook).

## Run

Use Python 3.11 or 3.12 with a fresh virtual environment. Run from the repository root:

```bash
python -m pip install -r Package_Detection_CNN/requirements.txt
python -m streamlit run Package_Detection_CNN/app.py
```

CPU inference is supported by PyTorch, although larger inference image sizes may take longer. An appropriate CPU/GPU PyTorch installation may be required for your operating system. No separate API key or training dataset is needed for inference.

Choose **Upload** for a JPG/PNG/WEBP file or **Built-in sample** to inspect an original procedural illustration of a damaged carton (not a photo or part of the dataset). In Detection settings, adjust confidence/IoU/image size, press **Analyze image**, review annotated boxes, class counts and the predicted broken/open review flags, and export PNG or CSV. The current result remains available on reruns; new images or changed thresholds require fresh analysis. Clear removes the current result and uploaded input. Predictions, confidence, review flags and elapsed time are model outputs, not a guarantee of condition or per-image accuracy. Uploaded inputs and results are session-scoped (not shared or archived), and the app uses no external inference API.

The four trained labels are `Box`, `Box_broken`, `Open_package`, and `Package`. The original notebook training log reports validation on 240 images: precision 0.941, recall 0.893, mAP@0.5 0.947, mAP@0.5:0.95 0.851. These are historical validation metrics, not independently recalculated held-out test metrics.

## Training data attribution

The included archive's metadata identifies [Roboflow Package Detection, dataset version 4](https://universe.roboflow.com/roboflow-ngkro/package-detection-e1ssd/dataset/4), workspace/project `roboflow-ngkro/package-detection-e1ssd`. Its data.yaml marks the license **Private** and README.dataset.txt says **undefined**. Confirm permission before redistributing the archive or derived data; this inference demo does not extract or require it. The original notebook retains its Colab paths and prior training outputs. This UI uses only the preexisting checked-in best.pt; the generated sample is original code-generated artwork and contains no training images or real parcel identifiers.

For compatibility testing see the [repository's test instructions](../README.md#regression-tests).
