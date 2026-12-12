<div align="center">

# Supervised Learning Models: House Price & Titanic Survival Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Web_App-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML_Models-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Processing-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)

An interactive Flask web dashboard demonstrating end-to-end supervised machine learning workflows—combining **Linear Regression** for residential property valuation and **Logistic Regression** for binary survival classification.

[Quick Start](#-quick-start) • [Model Architecture](#-model-overview) • [Live Inference](#-interactive-dashboard) • [Project Structure](#-project-structure)

</div>

---

## 📊 Model Overview

| Task | Algorithm | Dataset | Preprocessing | Evaluation Metrics |
| :--- | :--- | :--- | :--- | :--- |
| **House Price Prediction** | Linear Regression | `Housing.csv` | Median imputation & One-Hot Encoding | $R^2$ Score, Mean Squared Error (MSE) |
| **Survival Classification** | Logistic Regression | `Titanic-Dataset.csv` | Missing value imputation & dummy encoding | Classification Accuracy, Confusion Matrix |

---

## 🖥️ Interactive Dashboard

<details>
<summary><b>1. House Price Prediction Module (Click to expand)</b></summary>
<br>

- **Automated Feature Encoding:** Converts binary attributes (`mainroad`, `airconditioning`, `guestroom`, `basement`, `hotwaterheating`, `prefarea`) and multi-class `furnishingstatus` into numerical features.
- **Visual Diagnostics:** Renders an **Actual vs. Predicted** scatter plot against the ideal $y = x$ reference line directly in the browser.
- **Custom Estimator:** Allows users to input square footage, bedrooms, bathrooms, stories, parking spaces, and amenities to compute real-time price estimates.

</details>

<details>
<summary><b>2. Titanic Survival Prediction Module (Click to expand)</b></summary>
<br>

- **Data Cleaning Pipeline:** Imputes missing `Age` values with the median and `Embarked` ports with the mode before encoding categorical variables.
- **Visual Diagnostics:** Generates a **Confusion Matrix Heatmap** highlighting True Positives, True Negatives, False Positives, and False Negatives on the 20% held-out test split.
- **Passenger Simulator:** Predicts survival outcomes (`0` or `1`) along with exact survival probability percentages for custom passenger profiles.

</details>

---

## 📁 Project Structure

```text
├── app.py                 # Flask server, ML pipelines, Matplotlib/Seaborn plots & HTML UI
├── Housing.csv            # Residential housing features and sale prices
├── Titanic-Dataset.csv    # Passenger demographics and survival labels
├── requirements.txt       # Python package dependencies
└── README.md              # Project documentation
