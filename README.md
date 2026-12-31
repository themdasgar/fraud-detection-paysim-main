# 🛡️ FinSentry AI – Financial Fraud Intelligence Dashboard

**Repository:** `fraud-detection-paysim-main`

FinSentry AI is a machine learning-based financial fraud detection project developed using the PaySim mobile-money transaction dataset.

It uses XGBoost, SHAP explainability, and Streamlit to identify suspicious transactions, analyze fraud patterns, and support financial risk investigation.

FinSentry AI analyzes **6.3 million+ simulated mobile-money transactions** to identify suspicious activities, estimate fraud risk, and provide explainable insights through an interactive financial intelligence dashboard.

## 🚀 Project Overview

Financial fraud detection is challenging because fraudulent transactions represent only a very small percentage of total transactions.

FinSentry AI addresses this challenge using machine learning techniques, time-based evaluation, and explainable AI to detect potential fraud, investigate suspicious transactions, and understand model predictions.

## ✨ Key Features

### 🤖 AI Fraud Detection
- XGBoost-based fraud prediction.
- Random Forest baseline model.
- Imbalanced dataset handling.
- Time-based model evaluation.
- Interactive fraud detection threshold tuning.

### 📊 Fraud Intelligence Dashboard
- Financial Fraud Overview with interactive KPI cards.
- Fraud Alert Monitoring Center.
- Analyst Investigation Queue.
- Business Impact Analysis.
- Transaction Explorer.
- Interactive What-if Simulator.
- Fraud Analytics by transaction type.
- Downloadable transaction and investigation reports.
- Live Date, Day and Time display.

### 🎨 Dashboard Customization
- White theme.
- Black theme.
- Gray theme.
- Light Pink theme.

### 🧠 Explainable AI – SHAP
- Global SHAP feature importance.
- Individual transaction explanations.
- Feature-level fraud prediction insights.
- What-if prediction explanations.

## 📊 Dataset

- **Dataset:** PaySim Mobile Money Dataset.
- **Total Transactions:** 6,362,620.
- **Fraud Rate:** Approximately 0.13%.
- **Evaluation Strategy:** Last seven days held out for testing.
- **Target Variable:** `isFraud`.

The PaySim dataset is synthetic and represents simulated mobile-money transactions.

## 📈 Model Performance

XGBoost evaluation results at the default classification threshold of 0.50:

| Metric | Score |
|---|---:|
| Accuracy | 77.36% |
| Precision | 4.16% |
| Recall | 85.28% |
| F1-Score | 7.92% |
| ROC-AUC | 0.91 |
| PR-AUC | 0.33 |

**Model Evaluation Insights:**

- High recall helps identify a large proportion of fraudulent transactions.
- Low precision indicates that some legitimate transactions are incorrectly flagged.
- ROC-AUC and PR-AUC measure ranking performance using prediction probabilities.
- Classification metrics can change when the dashboard's fraud detection threshold is adjusted.

## 🧠 Explainable AI – SHAP

SHAP (SHapley Additive exPlanations) helps explain how individual features influence model predictions.

Key insights:

- Transaction type is an important predictive feature.
- Transaction amount contributes to fraud prediction.
- Global feature importance explains overall model behavior.
- Local explanations help investigate individual transactions.

Global SHAP results are stored in:

`models/shap_global_importance.csv`

## 🖥️ Interactive Dashboard

Run the dashboard from the project root:

```bash
streamlit run app/streamlit/dashboard.py
```

The dashboard provides:

1. Financial Fraud Overview.
2. Global SHAP Feature Importance.
3. Machine Learning Model Performance.
4. Fraud Analytics Dashboard.
5. Fraud Alert Monitoring.
6. Analyst Investigation Queue.
7. Business Impact Analysis.
8. Transaction Explorer.
9. What-if Simulator.
10. Downloadable CSV Reports.
11. Custom Themes and Live Date & Time.

## 🛠️ Technologies Used

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- PyArrow

## 📁 Project Structure

```text
FinSentry-AI/
│
├── app/
│   └── streamlit/
│       └── dashboard.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── xgboost_gpu_model.json
│   └── shap_global_importance.csv
│
├── src/
│   ├── config.py
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── explain/
│   └── utils/
│
├── requirements.txt
├── README.md
└── LICENSE
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/themdasgar/fraud-detection-paysim-main.git
```

### 2. Navigate to the project folder

```bash
cd fraud-detection-paysim-main
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment (Windows)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Prepare project artifacts

Ensure the processed PaySim feature dataset, trained XGBoost model, and global SHAP importance file are available at their expected paths before launching the dashboard.

### 7. Run the dashboard

```bash
streamlit run app/streamlit/dashboard.py
```

## ⚠️ Known Limitations

- PaySim is a synthetic dataset, not real banking data.
- The dataset has a highly imbalanced fraud distribution.
- False-positive predictions can occur.
- Temporal features may learn simulator-specific patterns.
- Advanced per-account transaction history features are not currently included.
- Real-world deployment would require further validation.

## 🔮 Future Improvements

- Improve fraud detection precision.
- Add real-time transaction monitoring.
- Introduce advanced transaction velocity features.
- Improve model calibration.
- Integrate real-world financial transaction data.
- Enhance fraud investigation and reporting capabilities.

## 👨‍💻 Author

**Md Asgar Ansari**

GitHub: https://github.com/themdasgar

FinSentry AI – Financial Fraud Intelligence Dashboard

*Machine Learning | Data Science | Explainable AI*