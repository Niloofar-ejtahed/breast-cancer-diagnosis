import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_curve, auc
import os

from data_loader import load_wbcd, load_wdbc, load_simulated

os.makedirs('results/figures', exist_ok=True)

datasets = {
    'WBCD': {'loader': load_wbcd, 'target': 'class'},
    'WDBC': {'loader': load_wdbc, 'target': 'diagnosis'},
    'Synthetic': {'loader': load_simulated, 'target': 'هدف'}
}

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'SVM': SVC(kernel='rbf', random_state=42, probability=True),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
}

colors = ['blue', 'green', 'red', 'orange']

for dataset_name, config in datasets.items():
    print(f"\nProcessing {dataset_name}...")
    
    df = config['loader']()
    target = config['target']
    X = df.drop(target, axis=1)
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    plt.figure(figsize=(10, 8))
    
    for (name, model), color in zip(models.items(), colors):
        if not isinstance(model, (RandomForestClassifier, XGBClassifier)):
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
        else:
            X_train_scaled = X_train
            X_test_scaled = X_test
        
        model.fit(X_train_scaled, y_train)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title(f'ROC Curves - {dataset_name} Dataset')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'results/figures/roc_curves_{dataset_name.lower()}.png', dpi=300)
    plt.close()
    
    print(f"  ROC curves saved for {dataset_name}")

print("\nROC curves completed. All figures saved to results/figures/")