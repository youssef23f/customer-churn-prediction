# Customer Churn Prediction

<p align="center">
  <strong>Predict customer churn using Machine Learning</strong><br>
  A Random Forest classifier with an interactive Streamlit application.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-blue?logo=python">
  <img alt="Scikit--learn" src="https://img.shields.io/badge/Scikit--learn-Random%20Forest-orange?logo=scikitlearn">
  <img alt="Streamlit" src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit">
  <img alt="Docker" src="https://img.shields.io/badge/Container-Docker-2496ED?logo=docker">
</p>

## Overview

Customer Churn Prediction is a machine learning project that estimates whether a telecom customer is likely to leave the service. It uses customer demographic information, account and contract details, subscribed services, and billing information to generate a churn prediction.

The project includes a Random Forest model and a Streamlit application for interacting with the prediction workflow.

## Problem Statement

Customer churn can reduce recurring revenue and increase customer acquisition costs. Identifying customers who may leave can help businesses prioritize retention efforts.

This project approaches churn prediction as a binary classification task:

- **Class 0:** Customer does not churn.
- **Class 1:** Customer churns.

## Dataset

The project uses the Telco Customer Churn dataset:

`WA_Fn-UseC_-Telco-Customer-Churn.csv`

The dataset contains customer-level information covering areas such as:

- Demographic information
- Contract and account details
- Tenure
- Internet and additional services
- Billing and payment information

The model uses 19 input columns, as configured in the project pipeline.

## Model

A **Random Forest Classifier** is used to predict customer churn. Data preparation and model-training logic are maintained in the project's Python modules.

## Model Evaluation

The following results were reported for the evaluated test set.

### Key metrics

| Metric | Class 0 | Class 1 |
|---|---:|---:|
| F1-score | 0.82 | 0.63 |
| Recall | 0.76 | 0.78 |
| Support | 1,035 | 374 |

**ROC-AUC: 0.8419**

### Confusion matrix

Rows represent actual classes and columns represent predicted classes.

|  | Predicted 0 | Predicted 1 |
|---|---:|---:|
| **Actual 0** | 783 | 252 |
| **Actual 1** | 84 | 290 |

The ROC-AUC score indicates useful class-separation performance. The lower F1-score for Class 1 also shows that churn prediction remains an area for further improvement.

## Streamlit Application

The project includes a Streamlit interface (`app.py`) for using the trained model. Run the application locally with:

```bash
streamlit run app.py
```

## Project Structure

All project files are kept in the root directory.

```text
.
├── app.py
├── churn_model.joblib
├── config.py
├── data_prep.py
├── model.py
├── train.py
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Run with Docker

Build the image:

```bash
docker build -t customer-churn-prediction .
```

Run the container:

```bash
docker run --rm -p 8501:8501 customer-churn-prediction
```

Open `http://localhost:8501` in your browser.

## Future Improvements

- Tune the classification threshold to better balance churn recall and precision.
- Evaluate additional models and compare them with the Random Forest baseline.
- Use cross-validation and hyperparameter tuning.
- Add model explainability to help interpret churn predictions.
- Monitor model performance on new customer data.

## Disclaimer

This project is intended for educational and portfolio demonstration purposes. Predictions should be evaluated before being used in real business decisions.
