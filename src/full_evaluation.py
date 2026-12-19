import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
)
import os
import pickle

from data_loader import load_wbcd, load_wdbc, load_simulated

os.makedirs('results/reports', exist_ok=True)
os.makedirs('results/figures', exist_ok=True)

datasets = {
    'WBCD': load_wbcd,
    'WDBC': load_wdbc,
    'Synthetic': load_simulated
}

targets = {
    'WBCD': 'class',
    'WDBC': 'diagnosis',
    'Synthetic': 'هدف'
}

def get_models():
    return {
        'Logistic Regression': LogisticRegression(C=1, solver='lbfgs', max_iter=1000, random_state=42),
        'SVM': SVC(C=1, gamma='scale', kernel='rbf', probability=True, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=50, max_depth=None, min_samples_split=2, random_state=42),
        'XGBoost': XGBClassifier(learning_rate=0.1, max_depth=6, n_estimators=50, subsample=0.8, random_state=42, eval_metric='logloss'),
    }

def get_voting_model():
    estimators = [
        ('Logistic Regression', LogisticRegression(C=1, solver='lbfgs', max_iter=1000, random_state=42)),
        ('Random Forest', RandomForestClassifier(n_estimators=50, max_depth=None, min_samples_split=2, random_state=42)),
        ('XGBoost', XGBClassifier(learning_rate=0.1, max_depth=6, n_estimators=50, subsample=0.8, random_state=42, eval_metric='logloss'))
    ]
    return VotingClassifier(estimators=estimators, voting='soft')

all_results = []

for name, loader in datasets.items():
    print(f"\n{'='*70}")
    print(f"Dataset: {name}")
    print('='*70)
    
    df = loader()
    target = targets[name]
    X = df.drop(target, axis=1)
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = get_models()
    models['Voting Classifier'] = get_voting_model()
    
    for model_name, model in models.items():
        if 'Voting' not in model_name:
            model.fit(X_train_scaled, y_train)
        else:
            model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)
        
        print(f"\nModel: {model_name}")
        print(f"  Accuracy  : {accuracy:.4f}")
        print(f"  Precision : {precision:.4f}")
        print(f"  Recall    : {recall:.4f}")
        print(f"  F1-Score  : {f1:.4f}")
        print(f"  AUC       : {auc:.4f}")
        print(f"  Confusion Matrix:\n{cm}")
        
        all_results.append({
            'Dataset': name,
            'Model': model_name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1': f1,
            'AUC': auc,
            'TN': cm[0,0],
            'FP': cm[0,1],
            'FN': cm[1,0],
            'TP': cm[1,1]
        })
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f'AUC = {auc:.3f}', color='blue')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC - {name} - {model_name}')
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.savefig(f'results/figures/roc_{name}_{model_name.replace(" ", "_")}.png')
        plt.close()
        
        # Confusion Matrix Plot
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Benign', 'Malignant'])
        disp.plot(cmap='Blues', values_format='d')
        plt.title(f'Confusion Matrix - {name} - {model_name}')
        plt.tight_layout()
        plt.savefig(f'results/figures/cm_{name}_{model_name.replace(" ", "_")}.png')
        plt.close()

# ذخیره نتایج در یک فایل CSV جامع
df_results = pd.DataFrame(all_results)
df_results.to_csv('results/reports/full_evaluation_results.csv', index=False)

print("\n" + "="*70)
print("All results saved to: results/reports/full_evaluation_results.csv")
print("All figures saved to: results/figures/")
print(df_results.to_string(index=False))