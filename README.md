# Heart Disease Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.7%2B-11557c)
![License](https://img.shields.io/badge/License-MIT-green)

A machine learning project that predicts the **presence or absence of heart disease** in a patient based on clinical features, using a **Logistic Regression** classifier trained on a curated heart disease dataset.

---

## Table of Contents

- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [How the Model Works](#-how-the-model-works)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Setup & Run Locally](#-setup--run-locally)
- [Results](#-results)
- [Sample Prediction](#-sample-prediction)
- [Improvements & Future Work](#-improvements--future-work)
- [License](#-license)

---

##  Problem Statement

Cardiovascular diseases are the **leading cause of death globally**. Early and accurate detection can significantly improve patient outcomes. This project builds a binary classification model to predict whether a patient has heart disease based on 13 clinical attributes — helping clinicians make faster, data-informed decisions.

---

##  Dataset

| Property     | Details                                      |
|--------------|----------------------------------------------|
| **Source**   | UCI Machine Learning Repository (Heart Disease Dataset) |
| **Rows**     | 1,888                                        |
| **Features** | 13 clinical attributes                        |
| **Target**   | `0` = No Heart Disease, `1` = Heart Disease  |
| **Balance**  | ~52% positive / ~48% negative                |

### Feature Descriptions

| Feature     | Description                                               | Type       |
|-------------|-----------------------------------------------------------|------------|
| `age`       | Age of the patient (years)                                | Continuous |
| `sex`       | Sex (1 = male, 0 = female)                                | Binary     |
| `cp`        | Chest pain type (0–3)                                     | Categorical|
| `trestbps`  | Resting blood pressure (mm Hg)                            | Continuous |
| `chol`      | Serum cholesterol (mg/dl)                                 | Continuous |
| `fbs`       | Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)    | Binary     |
| `restecg`   | Resting ECG results (0–2)                                 | Categorical|
| `thalachh`  | Maximum heart rate achieved                               | Continuous |
| `exang`     | Exercise-induced angina (1 = yes, 0 = no)                 | Binary     |
| `oldpeak`   | ST depression induced by exercise relative to rest        | Continuous |
| `slope`     | Slope of peak exercise ST segment (0–3)                   | Categorical|
| `ca`        | Number of major vessels colored by fluoroscopy (0–4)      | Continuous |
| `thal`      | Thalassemia type (0–7)                                    | Categorical|

---

##  How the Model Works

### Logistic Regression

Logistic Regression models the **probability** that a given input belongs to the positive class (heart disease = 1) using the sigmoid function:

```
P(y=1 | X) = 1 / (1 + e^(-z))   where  z = w·X + b
```

Key choices in this implementation:

| Decision                | Rationale                                                       |
|-------------------------|-----------------------------------------------------------------|
| `StandardScaler`        | Features have very different scales (e.g., age vs. cholesterol); scaling prevents any single feature from dominating |
| `stratify=y` in split   | Preserves class balance in both train and test sets             |
| `max_iter=1000`         | Allows the solver enough iterations to converge on this dataset |
| `random_state=2`        | Ensures reproducible train/test splits                          |

---

##  Project Structure

```
heart_disease_prediction/
│
├── data/
│   └── data.csv                   # Raw dataset
│
├── notebooks/
│   └── heartdisease_prediction.ipynb  # Exploratory notebook
│
├── src/
│   ├── train.py                   # End-to-end training pipeline
│   └── predict.py                 # CLI inference script
│
├── models/
│   ├── logistic_regression.pkl    # Saved trained model
│   └── scaler.pkl                 # Saved StandardScaler
│
├── outputs/
│   ├── confusion_matrix.png       # Confusion matrix plot
│   └── roc_curve.png              # ROC-AUC curve plot
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🛠 Tech Stack

| Tool           | Purpose                       |
|----------------|-------------------------------|
| Python 3.10+   | Core language                 |
| pandas         | Data loading & manipulation   |
| NumPy          | Numerical operations          |
| scikit-learn   | ML model, preprocessing, metrics |
| Matplotlib     | Plotting confusion matrix & ROC |
| seaborn        | Statistical visualizations    |
| joblib         | Model serialization           |
| Jupyter        | Exploratory analysis notebook |

---

##  Setup & Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/heart-disease-prediction.git
cd heart-disease-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset

Place `data.csv` inside the `data/` folder:

```
data/data.csv
```

### 5. Train the Model

```bash
python src/train.py
```

This will:
- Print dataset stats and EDA summary
- Train and evaluate the model
- Save `models/logistic_regression.pkl` and `models/scaler.pkl`
- Save `outputs/confusion_matrix.png` and `outputs/roc_curve.png`

### 6. Run a Prediction

```bash
python src/predict.py
```

You'll be prompted to enter patient values interactively (defaults to a sample patient).

### 7. Explore the Notebook (Optional)

```bash
jupyter notebook notebooks/heartdisease_prediction.ipynb
```

---

##  Results

> *Fill in your actual numbers after running `python src/train.py`.*

| Metric              | Training Set | Test Set |
|---------------------|:------------:|:--------:|
| Accuracy            | ~76.5%       | ~74.6%   |
| ROC-AUC             | —            | —        |
| Precision (Disease) | —            | —        |
| Recall (Disease)    | —            | —        |
| F1-Score (Disease)  | —            | —        |

*Confusion matrix and ROC curve are saved to `outputs/` after training.*

---

##  Sample Prediction

```python
# Patient: 64-year-old male, cp=0, trestbps=120, chol=246, ...
input_data = (64, 1, 0, 120, 246, 0, 0, 96, 1, 2.2, 0, 1, 2)
# → Prediction: No Heart Disease  (confidence: XX%)
```

---

##  Improvements & Future Work

- [ ] Add cross-validation (K-Fold) for more robust accuracy estimates
- [ ] Experiment with Random Forest, XGBoost, and SVM classifiers
- [ ] Perform hyperparameter tuning with `GridSearchCV`
- [ ] Add SHAP values for model explainability
- [ ] Build a simple web interface with Streamlit or Flask
- [ ] Add unit tests for preprocessing and prediction functions

---

##  License

This project is licensed under the [MIT License](LICENSE).

---

>  If you found this useful, please consider giving it a star!
