import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

# 1. Feature Engineering & Quant Dataset Simulation
np.random.seed(42)
n_samples = 1000
dates = pd.date_range(start="2024-01-01", periods=n_samples, freq="D")

rsi = np.random.uniform(20, 80, n_samples)
sma_ratio = np.random.uniform(0.95, 1.05, n_samples)
volatility = np.random.uniform(0.01, 0.05, n_samples)
volume_change = np.random.normal(0, 0.1, n_samples)

signal = (0.3 * (rsi > 50) + 0.4 * (sma_ratio > 1.0) - 0.2 * volatility + np.random.normal(0, 0.2, n_samples)) > 0.2
target = signal.astype(int)

df = pd.DataFrame({
    'RSI': rsi,
    'SMA_Ratio': sma_ratio,
    'Volatility': volatility,
    'Volume_Change': volume_change,
    'Target': target
}, index=dates)

X = df[['RSI', 'SMA_Ratio', 'Volatility', 'Volume_Change']]
y = df['Target']

# 2. Model Training & Evaluation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"[ML Pipeline] Training Complete. Model Accuracy: {acc*100:.2f}%")

# 3. Save Diagnostics Matrix Visual
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Bearish', 'Bullish'], yticklabels=['Bearish', 'Bullish'])
plt.title(f'Random Forest Performance Matrix (Accuracy: {acc*100:.1f}%)')
plt.xlabel('Predicted Direction')
plt.ylabel('Actual Direction')
plt.tight_layout()
plt.savefig('model_evaluation.png')
print("[ML Pipeline] Artifact saved: model_evaluation.png")
