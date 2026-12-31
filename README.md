# 🛡️ fraud-detection-paysim-main AI – Financial Fraud Intelligence Dashboard

An end-to-end machine learning-powered financial fraud detection platform built using Python, XGBoost, Streamlit, and SHAP explainability.

FinSentry AI analyzes approximately 6.3 million simulated mobile-money transactions to identify suspicious activities, estimate fraud risk, and provide explainable insights for financial risk monitoring.

## 🚀 Project Overview

Financial fraud detection is challenging because fraudulent transactions represent only a very small percentage of total transactions.

FinSentry AI addresses this challenge using machine learning techniques and an interactive dashboard to detect potential fraud, explore suspicious transactions, and understand model predictions.

## ✨ Key Features

### AI Fraud Detection
- XGBoost-based fraud prediction.
- Random Forest baseline model.
- Imbalanced dataset handling.
- Time-based model evaluation.

### Fraud Intelligence Dashboard
- Fraud Alert Monitoring.
- Investigation Queue for suspicious transactions.
- Business Impact Analysis.
- Transaction Explorer.
- Interactive What-if Simulator.
- Custom dashboard themes: White, Black, Gray, and Light Pink.

### Explainable AI
- Global SHAP feature importance.
- Individual transaction explanations.
- Feature-level fraud prediction insights.

## 📊 Dataset

- Dataset: PaySim Mobile Money Dataset.
- Total transactions: 6,362,620.
- Fraud rate: Approximately 0.13%.
- Evaluation: Last 7 days held out for testing.
- Target: Identify fraudulent transactions.

The dataset is synthetic and represents simulated mobile-money transactions.

## 📈 Model Performance

XGBoost evaluation results:

| Metric | Score |
|---|---:|
| Accuracy | 77.36% |
| Precision | 4.16% |
| Recall | 85.28% |
| F1-Score | 7.92% |
| ROC-AUC | 0.91 |
| PR-AUC | 0.33 |

Recall is particularly important because the model should identify as many fraudulent transactions as possible. Precision remains an area for improvement.

## 🧠 Explainable AI – SHAP

SHAP is used to understand how individual features influence fraud predictions.

Key insights:
- Transaction type is an important predictive feature.
- Transaction amount influences fraud probability.
- Global feature importance explains overall model behavior.
- Local explanations help investigate individual transactions.

Global SHAP results are available in:

`models/shap_global_importance.csv`

## 🖥️ Dashboard

Run the dashboard using:

```bash
streamlit run app/streamlit/dashboard.py
```

The interactive dashboard includes fraud monitoring, transaction investigation, model insights, business impact analysis, and what-if prediction simulation.

## 🛠️ Technologies Used

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Matplotlib
- Plotly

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
│   └── shap_global_importance.csv
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── explain/
│   └── utils/
│
├── config.py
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

### 3. Create virtual environment

```bash
python -m venv .venv
```

### 4. Activate environment (Windows)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the dashboard

```bash
streamlit run app/streamlit/dashboard.py
```

## ⚠️ Known Limitations

- PaySim is a synthetic dataset, not real banking data.
- The dataset has a highly imbalanced fraud distribution.
- False-positive predictions can occur.
- Temporal features may learn simulator-specific patterns.
- No advanced per-account transaction history features are currently included.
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

FinSentry AI – Financial Fraud Intelligence Dashboard

Machine Learning | Data Science | Explainable AI

## Author

Md Asgar Ansari · [GitHub](https://github.com/themdasgar)