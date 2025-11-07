# 💳 Credit Card Fraud Detection Prototype

This project implements a high-performance machine learning solution for detecting fraudulent credit card transactions, achieving **100% Recall** on the test dataset. The final model is deployed as a functional web application using **Streamlit**.

[cite_start]This project aligns with the **Week 6 Prototype Deployment Milestone** of the Minor Project Plan[cite: 48].

## 🌟 Key Outcomes & Model Performance

The primary goal was to maximize **Recall** (to ensure no fraud is missed) while maintaining high **Precision**.

| Model | Accuracy | Precision | **Recall** |
| :--- | :---: | :---: | :---: |
| Logistic Regression | 0.9650 | 0.9772 | 0.9521 |
| **Random Forest (Final)** | **0.9998** | **0.9997** | **1.0000** |
| XGBoost | 0.9997 | 0.9994 | **1.0000** |

* **Recall of 1.0000 (100%):** The deployed model successfully identified **every single fraudulent transaction** in the test set.
* **ROC AUC:** Both Random Forest and XGBoost achieved an Area Under the Curve (AUC) of **1.0000**, confirming their superior classification ability.

## ⚙️ Deployment & How to Run

[cite_start]The final model is deployed using **Streamlit**[cite: 41].

### Requirements

1.  Clone this repository.
2.  Install the required Python packages:
    ```bash
    pip install -r requirements.txt
    ```

### Execution

1.  Ensure the necessary model files (`random_forest_model.joblib` and `scaler.joblib`) are in the project root.
2.  Run the Streamlit application from your terminal:
    ```bash
    streamlit run app.py
    ```

## 🏗️ Project Architecture

1.  **Data Source:** Kaggle European Credit Card Transactions Dataset.
2.  **Imbalance Handling (Week 3 Milestone):** The highly imbalanced raw data was addressed to create a balanced dataset (50% Fraud, 50% Non-Fraud).
3.  [cite_start]**Preprocessing:** All features were normalized (Normalization was a Week 2 Milestone)[cite: 36]. The final model uses a **29-feature set** (`V1`-`V28` and `Amount`).
4.  [cite_start]**Model Training (Week 4 & 5 Milestones):** Advanced models (Random Forest and XGBoost) were trained and compared against baseline models[cite: 39, 40].
5.  [cite_start]**Deployment (Week 6 Milestone):** The best-performing model (Random Forest) was deployed using Streamlit[cite: 41].

---
[cite_start]*Submitted by [Your Name] as part of the Minor Project requirements.* [cite: 4]