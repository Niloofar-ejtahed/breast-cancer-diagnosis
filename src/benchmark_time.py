import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from data_loader import load_simulated

# بارگذاری دیتاست Synthetic
print("Loading Synthetic Dataset...")
df = load_simulated()
X = df.drop('هدف', axis=1)
y = df['هدف']

# تقسیم داده
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# نرمال‌سازی
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# تعریف مدل‌ها (با پارامترهای بهینه)
models = {
    'Logistic Regression': LogisticRegression(C=1, solver='lbfgs', max_iter=1000, random_state=42),
    'SVM': SVC(C=1, gamma='scale', kernel='rbf', probability=True, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=50, max_depth=None, min_samples_split=2, random_state=42),
    'XGBoost': XGBClassifier(learning_rate=0.1, max_depth=6, n_estimators=50, subsample=0.8, random_state=42, eval_metric='logloss')
}

print("\nBenchmarking Training Time on Synthetic Dataset (5208 samples, 26 features)")
print("="*60)

results = []

for name, model in models.items():
    start = time.time()
    model.fit(X_train_scaled, y_train)
    end = time.time()
    train_time = end - start
    
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:, 1])
    
    results.append({
        'Model': name,
        'Train Time (seconds)': round(train_time, 3),
        'Accuracy': round(accuracy, 4),
        'AUC': round(auc, 4)
    })
    
    print(f"{name}: {train_time:.3f} seconds")

# نمایش نتایج به صورت جدول
df_results = pd.DataFrame(results)
print("\n" + "="*60)
print("Summary of Training Times and Performance")
print("="*60)
print(df_results.to_string(index=False))