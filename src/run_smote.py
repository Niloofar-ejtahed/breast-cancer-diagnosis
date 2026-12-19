import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import os

from data_loader import load_simulated

os.makedirs('results/reports', exist_ok=True)

# بارگذاری دیتاست شبیه‌سازی‌شده
print("Loading Synthetic Dataset...")
df = load_simulated()
target = 'هدف'
X = df.drop(target, axis=1)
y = df[target]

# تقسیم داده
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# اعمال SMOTE روی داده‌های آموزش
print("\nApplying SMOTE on training data...")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
print(f"After SMOTE: {pd.Series(y_train_resampled).value_counts().to_dict()}")

# تعریف مدل‌ها
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'SVM': SVC(kernel='rbf', random_state=42, probability=True),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
}

results = []

print("\n" + "="*60)
print("RUNNING MODELS WITH SMOTE ON SYNTHETIC DATASET")
print("="*60)

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # نرمال‌سازی
    if not isinstance(model, (RandomForestClassifier, XGBClassifier)):
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_resampled)
        X_test_scaled = scaler.transform(X_test)
    else:
        X_train_scaled = X_train_resampled
        X_test_scaled = X_test
    
    start = time.time()
    model.fit(X_train_scaled, y_train_resampled)
    train_time = time.time() - start
    
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None
    
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'AUC': auc,
        'Train Time': train_time
    })
    
    print(f"  Accuracy: {accuracy*100:.2f}%")
    print(f"  Recall: {recall:.4f}")
    print(f"  AUC: {auc:.4f}")

# ذخیره نتایج
results_df = pd.DataFrame(results)
print("\n" + "="*60)
print("FINAL RESULTS WITH SMOTE - SYNTHETIC DATASET")
print("="*60)
print(results_df.to_string(index=False))

results_df.to_csv('results/reports/synthetic_smote_results.csv', index=False)
print("\nResults saved to: results/reports/synthetic_smote_results.csv")