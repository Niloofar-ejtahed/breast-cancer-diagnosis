import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score
import os

from data_loader import load_simulated

os.makedirs('results/figures', exist_ok=True)

# بارگذاری دیتاست Synthetic
df = load_simulated()
X = df.drop('هدف', axis=1)
y = df['هدف']

# تقسیم داده
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# استانداردسازی
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# آموزش مدل Random Forest (به عنوان مدل منتخب برای Synthetic)
model = RandomForestClassifier(n_estimators=50, max_depth=None, min_samples_split=2, random_state=42)
model.fit(X_train_scaled, y_train)

# پیش‌بینی احتمال
y_proba = model.predict_proba(X_test_scaled)[:, 1]

# محاسبه Precision-Recall
precision, recall, _ = precision_recall_curve(y_test, y_proba)
avg_precision = average_precision_score(y_test, y_proba)

# رسم نمودار
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='blue', lw=2, label=f'PR Curve (AP = {avg_precision:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve - Synthetic Dataset (Imbalanced)')
plt.legend(loc='lower left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/figures/precision_recall_curve_synthetic.png', dpi=300)
plt.close()

print("Precision-Recall curve saved to results/figures/precision_recall_curve_synthetic.png")