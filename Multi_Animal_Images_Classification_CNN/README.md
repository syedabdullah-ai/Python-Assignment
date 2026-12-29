# Multi Animal Images Classification CNN

A five-class animal classifier built from a trained TensorFlow/Keras convolutional neural network. The supported labels are cat, cow, deer, dog and lion.

## Files

- `app.py` — Streamlit interface
- `animal_inference.py` — input validation and CNN inference
- `convert_from_scratch_with_augmentation.keras` — original trained model
- `Multi_Animals_Images_Classification_CNN.ipynb` — original training notebook
- `requirements.txt` — app dependencies

From the repository root, create and activate a Python 3.11 or 3.12 virtual environment, then run:

```bash
python -m pip install -r Multi_Animal_Images_Classification_CNN/requirements.txt
python -m streamlit run Multi_Animal_Images_Classification_CNN/app.py
```

The app loads the bundled native Keras model on the first prediction. No training or API key is needed. Upload a JPG, PNG or WEBP image and press **Classify animal**. Predictions remain visible on reruns until the uploaded image changes.

The CNN accepts raw RGB pixels resized to its saved input dimensions; its internal rescaling layer handles normalization. The model scores are not calibrated confidence estimates and are restricted to five classes. It can assign a high score to unfamiliar images. The original notebook reports 56% test accuracy; this is a historical result, not accuracy independently measured by the app.

The training notebook uses the Kaggle dataset `miadul/animal-image-classification-5-species`. Verify the dataset's usage terms before redistributing it. Its final optional Gradio demo requires Gradio to be installed separately and uses the saved native Keras model, not the legacy pickle. Run the notebook from this directory so it can import `animal_inference.py`.

For compatibility testing see the [repository's test instructions](../README.md#regression-tests).
