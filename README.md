# 📈 Quant Signal MLOps Pipeline

An automated, serverless MLOps pipeline predicting daily market direction using a Random Forest Classifier. The pipeline executes automated daily model retraining, performance evaluation, and diagnostic artifact generation via GitHub Actions.

![Daily ML Pipeline](https://github.com/jamesruga/quant-signal-mlops/actions/workflows/ml_pipeline.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random_Forest-F7931E.svg)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-Serverless_MLOps-2088FF.svg)

---

## 🏗 Architecture Overview

```
[ Scheduled Trigger ] 
(00:00 EAT / 21:00 UTC)
         │
         ▼
┌────────────────────────────────────────────────────────┐
│ GitHub Actions Cloud Runner (ubuntu-latest)            │
│                                                        │
│  1. Checkout Codebase & Setup Python 3.10 Environment │
│  2. Ingest Dataset & Engineer Features (`src/train.py`) │
│  3. Train Random Forest & Evaluate Performance Metrics │
│  4. Save Diagnostic Matrix Plot (`model_evaluation.png`)│
│  5. Auto-commit Visual Artifacts under `jamesruga`     │
└────────────────────────────────────────────────────────┘
         │
         ▼
[ Live README Confusion Matrix ]
```

---

## 📊 Model Evaluation & Confusion Matrix

The visual below reflects the classifier's performance matrix and is updated dynamically on every scheduled retraining run.

![Model Evaluation Matrix](model_evaluation.png)

---

## 🚀 Key Features

* **Automated MLOps Pipeline:** Headless model training and evaluation triggered on a daily schedule (`0 21 * * *` UTC).
* **Feature Engineering:** Simulates key quantitative trading indicators including RSI, Moving Average Ratios, Volatility metrics, and Volume Delta.
* **DevSecOps Integration:** Configured with Fine-Grained Personal Access Tokens using strict Principle of Least Privilege (`contents: write`).
* **Automated Attribution:** Cloud commits automatically linked to `jamesruga07@gmail.com` to maintain contribution graph tracking.

---

## 🛠 Tech Stack

* **Language & Frameworks:** Python 3.10, Scikit-learn, Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **CI/CD & Cloud Workflows:** GitHub Actions
* **Environment:** Termux CLI, Git

---

## 💻 Local Execution

```bash
# Clone repository
git clone [https://github.com/jamesruga/quant-signal-mlops.git](https://github.com/jamesruga/quant-signal-mlops.git)
cd quant-signal-mlops

# Install requirements
pip install -r requirements.txt

# Run model training locally
python src/train.py
```

---

## 📜 License

Distributed under the MIT License.
