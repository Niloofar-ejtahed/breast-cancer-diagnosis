# Breast Cancer Diagnosis Using Machine Learning

## Overview

This repository contains the implementation of the research project entitled:

**"Designing an Integrated Framework for Breast Cancer Diagnostic Services in an E-Health Platform Using Machine Learning"**

This project focuses on designing and evaluating an integrated machine learning-based framework for breast cancer diagnosis within an Electronic Health (E-Health) platform.

The research investigates different machine learning algorithms, data preprocessing techniques, class imbalance handling methods, model evaluation strategies, and model interpretability approaches.

The main objective is to provide a structured computational framework that can support the development of intelligent diagnostic services in E-Health environments.

> **Research Scope:** This repository represents an academic research implementation and a proposed framework. It has not been clinically validated or deployed as a fully operational hospital diagnostic system.

---

## Research Objectives

The main objectives of this research are:

- Designing an integrated framework for machine learning-based breast cancer diagnosis.
- Investigating and preprocessing multiple breast cancer datasets.
- Evaluating different machine learning classification algorithms.
- Addressing class imbalance using the SMOTE technique.
- Comparing individual machine learning models with a Voting Classifier.
- Evaluating model performance using multiple classification metrics.
- Investigating feature importance and model interpretability using SHAP.
- Selecting a final model based on predictive performance, interpretability, and computational considerations.

---

## Datasets

Three datasets were used in the experiments:

| Dataset | Number of Samples | Number of Features | Description |
|---|---:|---:|---|
| WBCD | 699 | 9 | Wisconsin Breast Cancer Dataset |
| WDBC | 569 | 30 | Wisconsin Diagnostic Breast Cancer Dataset |
| Synthetic | 5,208 | 26 | Artificially generated classification dataset |
| **Total** | **6,476** | - | **Three datasets** |

### 1. Wisconsin Breast Cancer Dataset (WBCD)

The WBCD dataset contains 699 samples and 9 input features. It includes samples classified into two categories: benign and malignant.

### 2. Wisconsin Diagnostic Breast Cancer Dataset (WDBC)

The WDBC dataset contains 569 samples and 30 numerical features derived from digitized images of fine needle aspirates of breast masses.

### 3. Synthetic Dataset

A synthetic dataset containing 5,208 samples and 26 features was generated using the `make_classification` function from Scikit-learn.

The dataset was designed to provide a simulated binary classification problem with informative, redundant, and repeated features.

The synthetic dataset was used to investigate model behavior under simulated conditions, including class imbalance.

**Important:** The synthetic dataset does not contain real patient records and does not represent an actual Iranian patient population. Its results should be interpreted only within the scope of computational experiments.

### Dataset Sources

The WBCD and WDBC datasets are publicly available research datasets. Their original documentation and licensing conditions should be consulted when using or redistributing the data.

---

## Machine Learning Algorithms

The following machine learning algorithms were investigated:

1. Logistic Regression
2. Support Vector Machine (SVM) with RBF kernel
3. Random Forest
4. XGBoost
5. Voting Classifier

The Voting Classifier was included to investigate whether combining multiple machine learning models could improve classification performance.

---

## Data Preprocessing

The preprocessing workflow includes the following steps:

- Handling missing values using median imputation.
- Encoding categorical variables where applicable.
- Feature standardization using StandardScaler.
- Splitting datasets into training and testing subsets.
- Addressing class imbalance using SMOTE.
- Hyperparameter optimization using GridSearchCV with cross-validation.

To prevent data leakage, preprocessing parameters are fitted using training data, and SMOTE is applied only during the training process. The test set remains separate for independent model evaluation.

---

## Model Evaluation

The models were evaluated using the following performance metrics:

| Metric | Description |
|---|---|
| Accuracy | Overall classification accuracy |
| Precision | Proportion of correctly predicted positive samples |
| Recall | Ability to identify actual positive samples |
| Specificity | Ability to identify actual negative samples |
| F1-Score | Harmonic mean of Precision and Recall |
| ROC Curve | Receiver Operating Characteristic |
| AUC | Area Under the ROC Curve |

Using multiple evaluation metrics provides a more comprehensive assessment of model performance, particularly when dealing with imbalanced datasets.

---

## Model Interpretability

To investigate model behavior and improve the interpretability of the results, two approaches were used:

### Feature Importance

Random Forest feature importance was investigated to identify influential features within the Random Forest model.

### SHAP Analysis

SHAP (SHapley Additive exPlanations) was used to explain the contribution of individual features to model predictions.

These approaches provide complementary insights into model behavior. However, feature importance and SHAP values should not be interpreted as evidence of causal relationships or as independent proof of clinical risk factors.

---

## Repository Structure

The project is organized as follows:

```text
breast_cancer_project/
│
├── app.py
├── main.py
├── check_columns.py
│
├── data/
│   ├── raw/
│   │   ├── breast-cancer-wisconsin.data
│   │   ├── breast-cancer-wisconsin.names
│   │   ├── wdbc.data
│   │   ├── wdbc.names
│   │   ├── wpbc.data
│   │   └── wpbc.names
│   │
│   └── processed/
│       ├── data_breast_cancer_simulated.csv
│       └── wbcd_cleaned.csv
│
├── models/
│   ├── scaler_10feat.pkl
│   ├── scaler_wdbc.pkl
│   ├── voting_classifier_10feat.pkl
│   └── voting_classifier_wdbc.pkl
│
│
├── results/
│   ├── figures/
│   └── reports/
│
├── src/
│   ├── approach1_balanced.py
│   ├── approach2_imbalanced.py
│   ├── auc_comparison.py
│   ├── benchmark_time.py
│   ├── data_loader.py
│   ├── eda_complete.py
│   ├── feature_importance.py
│   ├── feature_importance_fa.py
│   ├── final_model_selection.py
│   ├── finalmodel_selection.py
│   ├── full_evaluation.py
│   ├── hyperparameter_tuning.py
│   ├── mean_comparison.py
│   ├── model_comparison_chart.py
│   ├── model_pipeline.py
│   ├── models.py
│   ├── precision_recall_curve.py
│   ├── roc_curves.py
│   ├── run_smote.py
│   ├── save_results.py
│   ├── shap_analysis.py
│   ├── shap_logistic.py
│   ├── simulate_data.py
│   ├── voting_classifier.py
│   └── voting_with_svm.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

### Directory Description

| Directory / File | Description |
|---|---|
| `app.py` | Application entry point |
| `main.py` | Main project execution script |
| `check_columns.py` | Dataset column inspection |
| `data/raw/` | Original dataset files |
| `data/processed/` | Processed and generated datasets |
| `models/` | Serialized machine learning models and preprocessing objects |
| `notebooks/` | Directory reserved for Jupyter notebooks |
| `results/figures/` | Generated plots and visualizations |
| `results/reports/` | Experimental reports and numerical results |
| `src/` | Python implementation modules |
| `requirements.txt` | Python project dependencies |
| `.gitignore` | Files and directories excluded from Git tracking |

---

## Experimental Results

The experiments demonstrated that model performance varies across datasets and evaluation metrics.

Logistic Regression was selected as the final model based on a combination of predictive performance, AUC, recall after applying SMOTE, interpretability, and computational considerations.

The selection was not based solely on achieving the highest accuracy in every dataset.

### Reported AUC Results

| Dataset | AUC |
|---|---:|
| WBCD | 99.50% |
| WDBC | 99.60% |
| Synthetic (before SMOTE) | 90.88% |

### Effect of SMOTE on Logistic Regression

The reported recall values for Logistic Regression on the synthetic dataset were:

| Metric | Before SMOTE | After SMOTE |
|---|---:|---:|
| Recall | 70.57% | 84.40% |

The increase in recall was approximately **13.8 percentage points**.

These results correspond to the reported experimental settings and should not be interpreted as evidence of clinical diagnostic accuracy.

---

## Technologies Used

The project uses the following technologies and Python libraries:

- Python
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- XGBoost
- Imbalanced-learn
- SHAP

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/USERNAME/breast-cancer-diagnosis.git
```

### 2. Navigate to the Project Directory

```bash
cd breast-cancer-diagnosis
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** The `requirements.txt` file should contain the verified package dependencies and compatible versions required by the project.

---

## Usage

The repository contains multiple Python scripts for data preprocessing, model training, evaluation, and interpretability analysis.

The main project files are:

- `main.py`
- `app.py`

Additional experimental implementations are available in the `src/` directory.

The execution order and required dependencies may vary depending on the selected experiment and script.

---

## Limitations

This research has several limitations:

- The absence of a comprehensive real-world dataset from Iranian breast cancer patients.
- The use of a synthetic dataset for part of the computational evaluation.
- The lack of independent multicenter clinical validation.
- The experiments primarily focus on structured tabular data.
- The proposed framework has not been deployed as a fully operational hospital system.

Therefore, the reported results should be interpreted as computational research findings rather than evidence of clinical diagnostic validity.

---

## Future Work

Potential directions for future research include:

- Evaluating the framework using real clinical datasets from Iranian healthcare centers.
- Conducting independent multicenter validation.
- Integrating mammography and other medical imaging data.
- Investigating genomic and multimodal medical data.
- Evaluating deep learning approaches.
- Assessing probability calibration and model reliability.
- Developing an operational version integrated with Electronic Health Records (EHR).
- Evaluating security, privacy, and interoperability requirements in healthcare environments.

---

## Reproducibility

The source code, experimental scripts, saved models, and generated results are provided to support research transparency and further investigation.

For reproducibility, users should consider the Python version, library versions, dataset sources, preprocessing configuration, model parameters, and experimental settings used in each implementation.

---

## Disclaimer

This repository is intended for academic and research purposes only.

The implemented models are not intended to replace professional medical judgment, clinical examination, or established diagnostic procedures.

The reported experimental results do not establish clinical validity, clinical safety, or suitability for real-world medical decision-making.

---

## Citation

If you use this project in academic research, please cite the original thesis:

**Ejtahed, N. (2026). _Designing an Integrated Framework for Breast Cancer Diagnostic Services in an E-Health Platform Using Machine Learning._ Master's Thesis, Islamic Azad University, Science and Research Branch, Fall 2026.**

---

## Author

**Niloofar Ejtahed**

- GitHub: https://github.com/Niloofar-ejtahed
- Research Area: Machine Learning, E-Health, Breast Cancer Diagnosis
- Academic Institution: Islamic Azad University, Science and Research Branch
- Academic Term: Fall 2026
