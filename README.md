# 🏦 BankVision – Bank Marketing Campaign Success Prediction

A Machine Learning classification project that predicts whether a customer is likely to subscribe to a bank term deposit as a result of a direct marketing campaign.

BankVision aims to support data-driven marketing decisions by identifying potential customers and helping banks prioritize their campaign efforts.

---

## 📌 Project Overview

Bank marketing campaigns often involve contacting a large number of customers, while only a small percentage actually subscribe to the offered term deposit.

This project develops and evaluates multiple classification models using demographic, financial, and campaign-related information to predict customer subscription behavior.

**Business Objective:** Identify customers with a higher likelihood of subscribing, helping marketing teams make more informed decisions.

---

## 🎯 Problem Statement

- **Problem Type:** Binary Classification
- **Target Variable:** `y`
- **Positive Class:** `yes` – Customer subscribed
- **Negative Class:** `no` – Customer did not subscribe

The dataset is imbalanced:

- Negative class (`no`): approximately 88.30%
- Positive class (`yes`): approximately 11.70%

Due to this class imbalance, model evaluation focuses on metrics beyond accuracy, particularly Precision, Recall, F1-Score, and PR-AUC.

---

## 📊 Dataset

The project uses the **Bank Marketing Dataset** (`bank-full.csv`).

| Property                      |  Value |
| ----------------------------- | -----: |
| Total Records                 | 45,211 |
| Original Features             |     16 |
| Target Variable               |      1 |
| Total Columns                 |     17 |
| Original Numerical Features   |      7 |
| Original Categorical Features |     10 |
| Modeling Input Features       |     15 |

The modeling dataset contains 15 input features after excluding the target variable and `duration`.

### Target Leakage Prevention

The `duration` feature represents the duration of a phone call. Since this information is only available after the call has taken place, using it would introduce target leakage when predicting customer subscription before contacting them.

Therefore, `duration` was excluded from the modeling features.

---

## 🔍 Exploratory Data Analysis (EDA)

The EDA stage explored:

- Target class distribution.
- Customer demographics.
- Financial characteristics.
- Campaign-related behavior.
- Subscription patterns across categorical features.
- Missing and `unknown` categorical values.

### Key Findings

- The dataset has a significant class imbalance.
- Subscription rates vary across job categories, marital statuses, and education levels.
- Younger customers and customers aged 65+ showed relatively high subscription rates in the observed data.
- Customers who subscribed generally had higher account balances.
- Higher campaign contact frequency was generally associated with lower subscription rates.
- Several categorical features contain `unknown` values.

These findings represent observed associations and should not be interpreted as causal relationships.

---

## ⚙️ Data Preprocessing

The preprocessing workflow was designed to maintain consistent transformations and reduce data leakage.

Main preprocessing steps:

1. Excluded `duration` from the input features.
2. Encoded the target variable using `LabelEncoder`.
3. Split the dataset into training and testing sets using an 80/20 split.
4. Applied stratified splitting to preserve the original class distribution.
5. Applied median imputation and `StandardScaler` to numerical features.
6. Applied most-frequent imputation and `OneHotEncoder` to categorical features.
7. Combined transformations using `ColumnTransformer` and `Pipeline`.

### Handling Class Imbalance

Four approaches were investigated:

- **Original Dataset:** Training with the original class distribution.
- **Random Oversampling:** Increasing minority-class samples through random resampling.
- **Class Weight:** Assigning higher importance to minority-class samples.
- **SMOTENC:** Generating synthetic minority-class samples while accounting for categorical features.

Sampling was performed inside the training pipelines during cross-validation to prevent information leakage into validation folds.

---

## 🤖 Model Development

Six classification algorithms were evaluated:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Random Forest
5. Linear Support Vector Machine (SVM)
6. XGBoost

### Cross-Validation Strategy

Models were compared using **5-Fold Stratified Cross-Validation** with the following configuration:

- `n_splits=5`
- `shuffle=True`
- `random_state=42`

Stratified splitting preserves the class distribution across the five folds, while shuffling and a fixed random state support reproducible evaluation.

### Evaluation Metrics

The following metrics were used:

- **Precision:** Measures how many predicted subscribers actually subscribed.
- **Recall:** Measures how many actual subscribers were correctly identified.
- **F1-Score:** Harmonic mean of Precision and Recall.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes.
- **PR-AUC:** Evaluates the Precision–Recall trade-off, particularly useful for imbalanced datasets.

---

## 🎯 Threshold Optimization

The default classification threshold of 0.50 was not assumed to be optimal for this imbalanced classification problem.

Instead, an **Out-of-Fold (OOF) threshold optimization** process was implemented.

### Optimization Workflow

1. Generated out-of-fold probabilities using `cross_val_predict` with `method="predict_proba"` on the training set.
2. Repeated this process for the candidate models.
3. Evaluated thresholds ranging from 0.10 to 0.90, using increments of 0.05.
4. Calculated Precision, Recall, and F1-Score for each model at every threshold.
5. Compared the results to select the final model and classification threshold.

**Final Selection:** XGBoost with a classification threshold of **0.20**, based on the F1-Score comparison.

The held-out test set was kept separate from threshold selection and used for final model evaluation.

---

## 🏆 Final Model Performance

The selected XGBoost model was evaluated on the held-out test set using the selected threshold of 0.20.

| Metric    | Test Score |
| --------- | ---------: |
| Accuracy  |     87.80% |
| Precision |     48.07% |
| Recall    |     52.93% |
| F1-Score  |     50.38% |
| ROC-AUC   |     80.65% |
| PR-AUC    |     46.70% |

### Confusion Matrix

|            | Predicted No | Predicted Yes |
| ---------- | -----------: | ------------: |
| Actual No  |        7,380 |           605 |
| Actual Yes |          498 |           560 |

### Results Interpretation

- The model correctly identified 560 actual subscribers.
- It missed 498 actual subscribers.
- It correctly classified 7,380 non-subscribers.
- It incorrectly classified 605 non-subscribers as potential subscribers.

The selected threshold provides a trade-off between Precision and Recall. Its suitability depends on the business cost of missing potential subscribers versus contacting customers who may not subscribe.

---

## 🖥️ Streamlit Application

The project includes an interactive Streamlit application called **BankVision**.

### Main Features

- **Overview:** Presents project information and model performance.
- **Single Prediction:** Estimates subscription probability for an individual customer.
- **Batch Prediction:** Accepts a CSV file and generates predictions for multiple customers.
- **Model Insights:** Displays evaluation metrics and the confusion matrix.

Each prediction includes:

- Estimated subscription probability.
- Final classification (`yes` or `no`) based on the selected threshold.

---

## 🗂️ Project Structure

```text
Bank-Marketing-Classification/
│
├── app/
│   └── app.py
│
├── data/
│   └── raw/
│       └── bank-full.csv
│
├── models/
│   └── xgboost_final_model.joblib
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   └── 03_preprocessing.ipynb
│
├── src/
│   └── models/
│       └── predict.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🚀 Installation and Usage

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd Bank-Marketing-Classification
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python -m streamlit run app/app.py
```

The application will open in your browser.

**Note:** The trained model must be available at:

`models/xgboost_final_model.joblib`

---

## 🛠️ Technologies Used

| Category                | Technologies                |
| ----------------------- | --------------------------- |
| Programming Language    | Python                      |
| Data Analysis           | Pandas, NumPy               |
| Data Visualization      | Matplotlib, Seaborn, Plotly |
| Machine Learning        | Scikit-learn, XGBoost       |
| Imbalanced Learning     | Imbalanced-learn            |
| Model Persistence       | Joblib                      |
| Web Application         | Streamlit                   |
| Development Environment | Jupyter Notebook            |
| Version Control         | Git, GitHub                 |

---

## 📚 Learning Outcomes

Through this project, I practiced:

- Exploratory Data Analysis.
- Data preprocessing and feature engineering.
- Handling imbalanced classification datasets.
- Building preprocessing and modeling pipelines.
- Comparing multiple classification algorithms.
- Applying 5-Fold Stratified Cross-Validation.
- Using different class imbalance strategies.
- Generating Out-of-Fold predictions.
- Optimizing classification thresholds.
- Evaluating classification models.
- Saving and loading trained ML pipelines.
- Building interactive ML applications using Streamlit.

---

## ⚠️ Limitations

- Predictions are estimates and do not guarantee customer behavior.
- The model is trained on historical campaign data and may not generalize to every future campaign.
- The selected threshold reflects the evaluation objective and may need adjustment based on actual business costs.
- The model identifies statistical patterns and does not establish causal relationships.
- Model performance may change when applied to new customer populations or future campaigns.

---

## 👨‍💻 Project Status

**Core machine learning workflow and Streamlit application implemented.**

Potential future improvements include:

- Model explainability using SHAP.
- Automated testing.
- Model deployment.
- Experiment tracking.
- Further hyperparameter optimization.

---

**BankVision – Turning Customer Data into Smarter Marketing Decisions.**
