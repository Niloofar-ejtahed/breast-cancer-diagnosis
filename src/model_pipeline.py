import pandas as pd
import numpy as np
import time
import os
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

from data_loader import load_wbcd, load_wdbc, load_simulated

# ایجاد پوشه reports
os.makedirs('results/reports', exist_ok=True)

# تعریف دیتاست‌ها و ستون هدف
datasets = {
    'WBCD': {'loader': load_wbcd, 'target': 'class'},
    'WDBC': {'loader': load_wdbc, 'target': 'diagnosis'},
    'Synthetic': {'loader': load_simulated, 'target': 'هدف'}
}

# تعریف مدل‌ها
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'SVM': SVC(kernel='rbf', random_state=42, probability=True),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
}

def evaluate_model(model, X_train, X_test, y_train, y_test):
    """آموزش و ارزیابی یک مدل"""
    # نرمال‌سازی (برای مدل‌هایی که نیاز دارن)
    if not isinstance(model, (RandomForestClassifier, XGBClassifier)):
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
    else:
        X_train_scaled = X_train
        X_test_scaled = X_test
    
    # زمان آموزش
    start = time.time()
    model.fit(X_train_scaled, y_train)
    train_time = time.time() - start
    
    # پیش‌بینی
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # معیارها
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None
    
    # ماتریس درهم‌ریختگی
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    return {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'AUC': auc,
        'Specificity': specificity,
        'Train Time': train_time,
        'Confusion Matrix': confusion_matrix(y_test, y_pred)
    }

def run_cross_validation(model, X, y, cv=5):
    """اجرای Cross-Validation"""
    if not isinstance(model, (RandomForestClassifier, XGBClassifier)):
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X
    
    cv_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring='accuracy')
    return {
        'mean': cv_scores.mean(),
        'std': cv_scores.std(),
        'scores': cv_scores
    }

def run_pipeline():
    """اجرای کل pipeline روی همه دیتاست‌ها"""
    all_results = {}
    
    for dataset_name, config in datasets.items():
        print(f"\n{'='*60}")
        print(f"Running on {dataset_name} Dataset")
        print('='*60)
        
        # بارگذاری داده
        df = config['loader']()
        target = config['target']
        X = df.drop(target, axis=1)
        y = df[target]
        
        # تقسیم داده
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        results = []
        
        for model_name, model in models.items():
            print(f"\n  Training {model_name}...")
            
            # ارزیابی مدل
            eval_result = evaluate_model(model, X_train, X_test, y_train, y_test)
            
            # Cross-Validation
            cv_result = run_cross_validation(model, X_train, y_train)
            
            # ذخیره نتایج
            result_row = {
                'Dataset': dataset_name,
                'Model': model_name,
                'Accuracy': eval_result['Accuracy'],
                'Precision': eval_result['Precision'],
                'Recall': eval_result['Recall'],
                'F1': eval_result['F1'],
                'AUC': eval_result['AUC'],
                'Specificity': eval_result['Specificity'],
                'Train Time': eval_result['Train Time'],
                'CV Mean': cv_result['mean'],
                'CV Std': cv_result['std']
            }
            results.append(result_row)
            
            print(f"    Acc: {eval_result['Accuracy']*100:.2f}% | Recall: {eval_result['Recall']:.4f} | AUC: {eval_result['AUC']:.4f}")
            print(f"    CV: {cv_result['mean']*100:.2f}% (+/- {cv_result['std']*100:.2f}%)")
        
        # ذخیره نتایج این دیتاست
        results_df = pd.DataFrame(results)
        results_df.to_csv(f'results/reports/{dataset_name.lower()}_model_results.csv', index=False)
        print(f"\n  Results saved to results/reports/{dataset_name.lower()}_model_results.csv")
        
        all_results[dataset_name] = results_df
    
    # نمایش خلاصه نهایی
    print(f"\n{'='*60}")
    print("SUMMARY - BEST MODEL PER DATASET")
    print('='*60)
    
    for dataset_name, df in all_results.items():
        best_idx = df['AUC'].idxmax() if not df['AUC'].isna().all() else df['Accuracy'].idxmax()
        best = df.iloc[best_idx]
        print(f"\n{dataset_name}:")
        print(f"  Best Model: {best['Model']}")
        print(f"  Accuracy: {best['Accuracy']*100:.2f}%")
        print(f"  Recall: {best['Recall']:.4f}")
        print(f"  AUC: {best['AUC']:.4f}")

if __name__ == "__main__":
    run_pipeline()