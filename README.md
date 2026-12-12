<div align="center">

# House Price Prediction Model (Linear Regression)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Web_App-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Linear_Regression-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Processing-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)

An interactive Flask web application that trains a **Linear Regression** model on residential housing data (`Housing.csv`), evaluates model performance ($R^2$ and MSE), visualizes actual vs. predicted prices, and provides a real-time price estimator.

[Quick Start](#-quick-start) • [Model Overview](#-model-overview) • [Features](#-interactive-features) • [Project Structure](#-project-structure)

</div>

---

## 📊 Model Overview

| Component | Details |
| :--- | :--- |
| **Algorithm** | Multiple Linear Regression (`scikit-learn`) |
| **Dataset** | `Housing.csv` (Residential property features & prices) |
| **Preprocessing** | Median imputation for numerical features; One-Hot Encoding (`drop_first=True`) for categorical variables |
| **Train / Test Split** | 80% Training / 20% Testing (`random_state=42`) |
| **Evaluation Metrics** | $R^2$ Score (Coefficient of Determination) & Mean Squared Error (MSE) |

---

## 🖥️ Interactive Features

<details open>
<summary><b>1. Automated Data Pipeline & Evaluation</b></summary>
<br>

- **Categorical Encoding:** Automatically converts binary indicators (`mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`) and multi-class `furnishingstatus` into numerical dummy variables.
- **Performance Metrics:** Computes and displays the test-set **$R^2$ Score** and **Mean Squared Error (MSE)** directly on the dashboard.

</details>

<details open>
<summary><b>2. Visual Diagnostics & Live Inference</b></summary>
<br>

- **Actual vs. Predicted Plot:** Renders a scatter plot comparing true housing prices against model predictions along the ideal $y = x$ reference line.
- **Custom Price Estimator:** Interactive web form allowing users to input square footage (`area`), `bedrooms`, `bathrooms`, `stories`, `parking`, `mainroad`, `airconditioning`, and `furnishingstatus` to generate instant house price predictions.

</details>

---

## 📁 Project Structure

```text
├── app.py                 # Flask web server, Linear Regression pipeline, Matplotlib plot & UI
├── Housing.csv            # Residential housing dataset
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
