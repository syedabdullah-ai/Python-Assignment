# Python & Machine Learning Assignments

A collection of Python exercises, exploratory data analysis, regression and classification notebooks, and two saved computer-vision models with runnable Streamlit interfaces.

## Run the two existing apps

Use Python 3.11 or 3.12. Run these commands from the repository root. Create a separate virtual environment for each app (TensorFlow and PyTorch have different dependencies).

### Animal Classification CNN

```bash
python -m venv .venv-animal
# Linux/macOS: source .venv-animal/bin/activate
# Windows: .venv-animal\Scripts\activate
python -m pip install -r Multi_Animal_Images_Classification_CNN/requirements.txt
python -m streamlit run Multi_Animal_Images_Classification_CNN/app.py
```

[Project files and model notes](Multi_Animal_Images_Classification_CNN/README.md). Uses the original saved five-class Keras CNN. No API key or retraining required.

### Package Detection Studio

```bash
python -m venv .venv-parcel
# Linux/macOS: source .venv-parcel/bin/activate
# Windows: .venv-parcel\Scripts\activate
python -m pip install -r Package_Detection_CNN/requirements.txt
python -m streamlit run Package_Detection_CNN/app.py
```

[Project files, training attribution and model notes](Package_Detection_CNN/README.md). Uses the original saved YOLO11n weights. See the individual README for limitations and dataset permissions.

## Notebook index

| Topic | Examples |
| --- | --- |
| Python fundamentals | [Assignment 1](Assinment%201%28Head-Office-batch-14%29.ipynb), [Assignment No. 1](Assinment%20No.1.ipynb), [Loops](Python_Loops_Assignment%20No%202.ipynb), [OOP](Python_OOPs_Assignment.ipynb) |
| Data analysis | [Exploratory analysis](Data_Analysis.ipynb), [Movie analysis](Movie_Data_Assignment.ipynb), [Customer/business analysis](businesss_analysis_project.ipynb) |
| Regression | [Housing prediction](Housing_Prediction.ipynb), [Regression assignment](Regression_Assignment.ipynb), [Student habits](Student_Habits_Perfomrmance.ipynb) |
| Classification | [Classification 1](Classification_Assignment_1.ipynb), [Classification 2](Classification_Assignment_2.ipynb), [Customer classification](Classification_Customer_Data_Analysis.ipynb) |
| Neural networks | [Student performance ANN](Student_Performance_Prediction_Using_ANN.ipynb), [Credit card fraud ANN](Credit_Card_Froud_ANN.ipynb), [Animal CNN](Animal_Classification_CNN.ipynb) |
| Computer vision demos | [Multi-animal CNN](Multi_Animal_Images_Classification_CNN/Multi_Animals_Images_Classification_CNN.ipynb), [Package detector](Package_Detection_CNN/Package_Detection_CNN.ipynb) |

### Reproducing coursework

The notebooks are preserved as historical learning work. Open each in Jupyter Notebook/Lab and run cells in order in an appropriate environment. Most tabular notebooks use nearby CSV files; the ANN notebooks using `google.colab.drive` need the original Google Drive datasets or local path changes. Other vision notebooks may require Kaggle/Colab data and GPU training. The inference apps above run independently using the saved weights, without downloading training datasets.

Dependencies for the notebooks vary (commonly Jupyter, NumPy, pandas, scikit-learn, Matplotlib, seaborn, and TensorFlow/Ultralytics for deep learning). Install only the dependencies indicated by the notebook. Do not paste external service keys into notebooks or commit private data.

Saved notebook outputs are historical experiment results, not a promise that later environments, data, or new predictions will reproduce the same metrics.

## Regression tests

With NumPy and Pillow installed, run:

```bash
python -m unittest discover -s tests -p "test_vision_demos.py" -v
```

If a recent Streamlit version is installed, run the entrypoint tests as well:

```bash
python -m unittest discover -s tests -p "test_streamlit_demos.py" -v
```

The test inputs are synthetic; the tests check image validation, preprocessing, score validation and detection export behavior. For optional real-model smoke tests activate the corresponding app environment, then set `RUN_ANIMAL_MODEL_SMOKE=1` or `RUN_PARCEL_MODEL_SMOKE=1` and run the same command. These are compatibility checks, not new accuracy measurements.

## Data usage

Existing datasets retain their own licenses and permissions. In particular, the parcel dataset metadata identifies the original Roboflow dataset and marks the license private/undefined. Confirm redistribution rights before sharing the archive or derived materials. Do not submit private or sensitive personal data to public demos.
