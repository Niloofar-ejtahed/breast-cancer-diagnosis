import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score
import time
import os

from data_loader import load_wbcd, load_wdbc, load_simulated

os.makedirs('results/reports', exist_ok=True)

datasets = {
    'WBCD': {'loader': load_wbcd, 'target': 'class'},
    'WDBC': {'loader': load_wdbc, 'target': 'diagnosis'},
    'Synthetic': {'loader': load_simulated, 'target': 'هدف'}
}

param_grids = {
    'Logistic Regression': {
        'C': [0.01, 0.1, 1, 10],
        'penalty': ['l2'],
        'solver': ['lbfgs']
    },
    'SVM': {
        'C': [0.1, 1, 10],
        'gamma': ['scale', 'auto'],
        'kernel': ['rbf']
    },
    'Random Forest': {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5]
    },
    'XGBoost': {
        'n_estimators': [50, 100],
        'max_depth': [3, 6, 9],
        'learning_rate': [0.01, 0.1],
        'subsample': [0.8, 1.0]
    }
}

results = []

print("Running Hyperparameter Tuning on all datasets...")
print("="*60)

for dataset_name, config in datasets.items():
    print(f"\nDataset: {dataset_name}")
    
    df = config['loader']()
    target = config['target']
    X = df.drop(target, axis=1)
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    if dataset_name != 'Synthetic':
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    
    for model_name, model in [
        ('Logistic Regression', LogisticRegression(random_state=42, max_iter=1000)),
        ('SVM', SVC(random_state=42, probability=True)),
        ('Random Forest', RandomForestClassifier(random_state=42)),
        ('XGBoost', XGBClassifier(random_state=42, eval_metric='logloss'))
    ]:
        print(f"  Tuning {model_name}...")
        
        start = time.time()
        grid = GridSearchCV(model, param_grids[model_name], cv=5, scoring='accuracy', n_jobs=-1)
        grid.fit(X_train, y_train)
        end = time.time()
        
        best_model = grid.best_estimator_
        y_pred = best_model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # محاسبه AUC
        y_proba = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None
        auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None
        
        results.append({
            'Dataset': dataset_name,
            'Model': model_name,
            'Best Params': str(grid.best_params_),
            'Accuracy': accuracy,
            'Recall': recall,
            'F1': f1,
            'AUC': auc,
            'Tuning Time': end - start
        })
        
        print(f"    Best Params: {grid.best_params_}")
        print(f"    Accuracy: {accuracy*100:.2f}%")
        print(f"    Recall: {recall:.4f}")

# ذخیره نتایج
results_df = pd.DataFrame(results)
results_df.to_csv('results/reports/hyperparameter_tuning_results.csv', index=False)
print("\n" + "="*60)
print("Hyperparameter Tuning completed. Results saved to results/reports/hyperparameter_tuning_results.csv")
print(results_df[['Dataset', 'Model', 'Accuracy', 'Recall', 'AUC']].to_string(index=False))