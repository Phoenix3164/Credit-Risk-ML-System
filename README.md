# Credit Risk ML System | End-to-End Machine Learning Application

An end-to-end Machine Learning project that predicts the likelihood of loan default based on an applicant's financial information, employment details, and credit history.

The project covers the complete ML lifecycle, from data exploration and preprocessing to model training, evaluation, probability calibration, API development, and cloud deployment.

**Live Application:** https://credit-risk-ml-system-ergr.onrender.com/

**GitHub Repository:** https://github.com/Phoenix3164/Credit-Risk-ML-System

---

## Project Overview

Credit risk assessment is an important process in financial institutions. Before approving a loan, lenders need to evaluate the possibility that an applicant may fail to repay it.

This project uses historical loan applicant data to develop a classification model that estimates the probability of loan default.

The trained model is integrated into a FastAPI application where users can enter applicant information and receive a credit risk assessment.

The application provides:
- Default probability.
- Predicted default classification.
- High Risk / Low Risk assessment.
- A user-friendly web interface.

## Live Demo

Try the deployed application:

**[Open Credit Risk Assessment Application](https://credit-risk-ml-system-ergr.onrender.com/)**

**[Explore FastAPI Documentation](https://credit-risk-ml-system-ergr.onrender.com/docs)**

---

## Machine Learning Workflow

### 1. Data Collection and Understanding

The project uses a credit risk dataset containing 32,581 records and 12 columns.

The dataset includes applicant information, loan details, and historical credit information.

The target variable is:

- `loan_status`
  - `0` – No loan default.
  - `1` – Loan default.

### 2. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand the dataset and identify potential data quality issues.

Activities included:
- Dataset structure and data type analysis.
- Statistical summaries.
- Missing value analysis.
- Target variable distribution.
- Numerical feature distributions.
- Categorical feature analysis.
- Correlation analysis and visualizations.

Libraries used: Pandas, NumPy, Matplotlib, and Seaborn.

### 3. Data Cleaning and Validation

Applied data validation techniques to improve dataset quality.

Steps included:
- Removing duplicate records.
- Removing invalid age records (below 18 or above 100).
- Checking employment length against applicant age.
- Removing extreme employment length values.
- Removing records with invalid loan amounts.
- Examining loan interest rate ranges.

### 4. Feature Selection and Data Splitting

Separated the independent variables (X) and dependent variable (y).

**Target variable:** `loan_status`

The dataset was divided using an 80:20 train-test split with stratification to preserve the target class distribution.

Random state: `42`

Features were categorized into:

**Numerical Features**
- person_age
- person_income
- person_emp_length
- loan_amnt
- loan_int_rate
- loan_percent_income
- cb_person_cred_hist_length

**Categorical Features**
- person_home_ownership
- loan_intent
- loan_grade
- cb_person_default_on_file

### 5. Handling Class Imbalance

Loan default prediction involves an imbalanced target variable, where non-default cases are more frequent than default cases.

To address this issue, class weighting was implemented using the `scale_pos_weight` parameter in XGBoost.

The class weight was calculated using the ratio of negative to positive samples.

This helps the model give greater importance to the minority default class.

### 6. Data Preprocessing

Implemented separate preprocessing pipelines for Logistic Regression and XGBoost using Scikit-learn.

**Numerical Feature Processing**
- Missing value imputation using median.
- StandardScaler for numerical features in Logistic Regression.

**Categorical Feature Processing**
- Missing value imputation using a constant value (`Missing`).
- One-Hot Encoding.
- `handle_unknown='ignore'` to handle previously unseen categories.

Used:
- SimpleImputer
- StandardScaler
- OneHotEncoder
- ColumnTransformer
- Pipeline

The preprocessing steps were integrated with the estimators to ensure consistent transformations during training and prediction.

### 7. Model Building

Developed and evaluated two classification models.

**Logistic Regression**
- Used as a baseline classification model.
- Implemented class weighting to address class imbalance.
- Applied numerical scaling and categorical encoding.

**XGBoost Classifier**
- Used as the primary model.
- Implemented class imbalance handling through `scale_pos_weight`.
- Integrated preprocessing using Scikit-learn pipelines.
- Used tree-based learning to capture complex relationships in the data.

### 8. Model Evaluation

Evaluated model performance using multiple classification metrics.

Evaluation techniques included:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report
- Precision-Recall Curve

Special attention was given to Precision and Recall because identifying potential loan defaults is important in credit risk assessment.

### 9. Cross-Validation and Hyperparameter Tuning

Implemented Stratified K-Fold Cross-Validation with 5 folds.

Used `RandomizedSearchCV` to identify suitable XGBoost hyperparameters.

Hyperparameter tuning included:
- Number of estimators.
- Maximum tree depth.
- Learning rate.

The search used:
- 150 parameter combinations.
- 5-fold stratified cross-validation.
- Average Precision as the optimization scoring metric.

### 10. Probability Calibration and Threshold Selection

Applied `CalibratedClassifierCV` with sigmoid calibration to improve the reliability of predicted probabilities.

Also implemented a classification threshold selection workflow using the Precision-Recall Curve.

The selected threshold is stored separately and used during inference instead of relying directly on the default classification threshold of 0.5.

### 11. Model Serialization

Saved the trained model and its classification threshold using Joblib.

Artifacts:

- `credit_risk_model.pkl` – Trained and calibrated ML model.
- `best_threshold.pkl` – Selected classification threshold.

These artifacts allow the application to load the trained model without retraining it whenever the API starts.

---

## Backend and Deployment

### FastAPI Integration

Integrated the trained ML model with FastAPI to provide real-time predictions through an API.

The application:
1. Accepts applicant information through an API request.
2. Validates the input using Pydantic.
3. Converts the input into a Pandas DataFrame.
4. Loads the saved ML model and threshold.
5. Generates the default probability using `predict_proba()`.
6. Applies the selected classification threshold.
7. Returns the prediction and risk category.

**Prediction Output**

The API returns:
- Default probability.
- Default prediction (0 or 1).
- Applied classification threshold.
- Risk classification (High Risk / Low Risk).

### Deployment

The application is deployed using Render.

Deployment components:
- FastAPI – Backend framework.
- Uvicorn – ASGI server.
- Render – Cloud hosting platform.
- GitHub – Source code and version control.

---

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Preprocessing | SimpleImputer, StandardScaler, OneHotEncoder |
| Model Evaluation | Classification Metrics, Confusion Matrix |
| Hyperparameter Tuning | RandomizedSearchCV |
| Probability Calibration | CalibratedClassifierCV |
| Model Serialization | Joblib |
| Backend | FastAPI |
| API Server | Uvicorn |
| Deployment | Render |
| Version Control | Git, GitHub |

---

## Project Structure

```text
Credit-Risk-ML-System/
│
├── static/
│   └── Frontend HTML, CSS and JavaScript files
│
├── UI Screenshot/
│   └── Application screenshots
│
├── Credit_Risk.ipynb
│   └── Complete ML development and preprocessing workflow
│
├── main.py
│   └── FastAPI application and prediction endpoint
│
├── credit_risk_dataset.csv
│   └── Credit risk dataset
│
├── credit_risk_model.pkl
│   └── Saved calibrated ML model
│
├── best_threshold.pkl
│   └── Saved classification threshold
│
├── requirements.txt
│   └── Python dependencies
│
├── runtime.txt
│   └── Python runtime configuration
│
└── render.yaml
    └── Render deployment configuration
```

---

## Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/Phoenix3164/Credit-Risk-ML-System.git
```

### 2. Navigate to the Project Directory

```bash
cd Credit-Risk-ML-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Mac/Linux**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the FastAPI Application

```bash
uvicorn main:app --reload
```

### 6. Access the Application

Open:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Future Improvements

- Add explainable AI techniques such as SHAP for feature-level explanations.
- Improve model monitoring and prediction tracking.
- Add more comprehensive input validation.
- Explore additional classification algorithms.
- Implement model versioning and automated retraining.
- Improve the application with more detailed risk insights.

---

## Disclaimer

This project is developed for educational and demonstration purposes. Its predictions should not be treated as professional financial advice or used as the sole basis for actual loan approval decisions.

---

## Author

**Yash Kunjir**

Data Science | Machine Learning | Generative AI

- GitHub: https://github.com/Phoenix3164
- Project Repository: https://github.com/Phoenix3164/Credit-Risk-ML-System
- Live Application: https://credit-risk-ml-system-ergr.onrender.com/

If you find this project interesting, feel free to explore the repository and share your feedback.

**Built with Python, Machine Learning, and FastAPI.**
