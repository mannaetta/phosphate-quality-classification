# Phosphate Quality Classification — Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Accuracy](https://img.shields.io/badge/Test%20Accuracy-88%25-green)

## Project Overview

Developed during an introductory internship in the IT Department of Phosboucraa (OCP Group), this proof of concept explores automated phosphate quality classification using supervised machine learning and an interactive Streamlit application.

## Dataset

The Python-generated synthetic dataset (`data/phosphate_qualite.csv`) contains 500 samples, eight input features, a sample identifier and a target variable. It does not contain actual industrial measurements.

| Feature | Description |
|---|---|
| `p2o5_pct` | Phosphorus pentoxide content |
| `humidite_pct` | Moisture content |
| `granulometrie_mm` | Particle size |
| `silice_pct` | Silica content |
| `carbonate_pct` | Carbonate content |
| `fer_pct` | Iron content |
| `temperature_sechage` | Drying temperature |
| `duree_broyage_min` | Grinding duration |

Target classes: A (high quality), B (medium quality), C (low quality).

## Exploratory Data Analysis

The dataset contained no missing values. A small number of outliers identified using the IQR method were retained. Pairwise feature correlations were generally weak.

![P2O5 distribution](assets/screenshots/p2o5_distribution.png)

![Feature boxplots](assets/screenshots/boxplots.png)

![Correlation matrix](assets/screenshots/correlation_matrix.png)

## Methodology

1. Exploratory analysis and data integrity checks.
2. Target encoding with LabelEncoder (A=0, B=1, C=2).
3. Stratified 80/20 train-test split (400 training and 100 test samples).
4. Feature standardization with StandardScaler fitted on training data only for the holdout evaluation.
5. Random Forest, SVM and XGBoost training and hyperparameter search using GridSearchCV with five-fold cross-validation.
6. Holdout evaluation, model selection and serialization.
7. Integration of the selected SVM and scaler into Streamlit.

## Experimental Results

| Model | Test accuracy | Correct predictions |
|---|---:|---:|
| **SVM** | **88%** | **88/100** |
| Random Forest | 86% | 86/100 |
| XGBoost | 84% | 84/100 |

![Model comparison](assets/screenshots/model_comparison.png)

### SVM Confusion Matrix

![SVM confusion matrix](assets/screenshots/confusion_matrix.png)

The SVM correctly classified 30 class A, 23 class B and 35 class C samples. Most errors involved the intermediate class B. SVM was selected for the application based on its highest observed test accuracy.

## Streamlit Application

The application accepts eight input parameters, standardizes them using the saved scaler, and returns a predicted quality class and class probabilities. It also provides a radar chart and downloadable PDF report.

![Application architecture](assets/screenshots/architecture.png)

### Dashboard
![Dashboard](assets/screenshots/dashboard.png)

### Input Parameters
![Input parameters](assets/screenshots/input_parameters.png)

### Prediction and Probabilities
![Prediction](assets/screenshots/prediction.png)

![Probabilities](assets/screenshots/probabilities.png)

### Sample Profile and PDF Export
![Radar chart](assets/screenshots/radar_chart.png)

![PDF export](assets/screenshots/pdf_export.png)

## Technologies

Python, Pandas, Scikit-learn, XGBoost, Jupyter Notebook, Streamlit.

## Project Structure

```text
phosphate-quality-classification/
├── assets/
│   └── screenshots/
├── data/
├── models/
├── notebooks/
├── app.py
└── README.md
```

## Run Locally

```bash
git clone https://github.com/mannaetta/phosphate-quality-classification.git
cd phosphate-quality-classification
pip install numpy pandas scikit-learn xgboost streamlit plotly joblib reportlab jupyter
streamlit run app.py
```

## Limitations and Future Work

The dataset is synthetic and the final test set contains only 100 observations. The reported accuracy is an experimental result, not evidence of industrial reliability. Future work includes validation on real laboratory measurements, model explainability using SHAP and potential integration with industrial information systems.

## Author

**Manna Ettahiri** — Software Engineering and Digitalization Engineering Student, ENSEM.

[LinkedIn](https://www.linkedin.com/in/ettahiri-manna-20943b386) | [GitHub](https://github.com/mannaetta)
