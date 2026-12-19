import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import os

from data_loader import load_wbcd, load_wdbc, load_simulated

os.makedirs('results/reports', exist_ok=True)

datasets = {
    'WBCD': {'loader': load_wbcd, 'target': 'class'},
    'WDBC': {'loader': load_wdbc, 'target': 'diagnosis'},
    'Synthetic': {'loader': load_simulated, 'target': 'هدف'}
}

models = [
    ('Logistic Regression', LogisticRegression(random_state=42, max_iter=1000)),
    ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('XGBoost', XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'))
]

results = []

print("Running Voting Classifier on all datasets...")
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
    
    voting_clf = VotingClassifier(estimators=models, voting='soft')
    voting_clf.fit(X_train, y_train)
    
    y_pred = voting_clf.predict(X_test)
    y_proba = voting_clf.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cv_score = cross_val_score(voting_clf, X_train, y_train, cv=5, scoring='accuracy').mean()
    
    results.append({
        'Dataset': dataset_name,
        'Model': 'Voting Classifier (LR + RF + XGB)',
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'AUC': auc,
        'CV Mean': cv_score
    })
    
    print(f"  Accuracy: {accuracy*100:.2f}%")
    print(f"  Recall: {recall:.4f}")
    print(f"  AUC: {auc:.4f}")
    print(f"  CV Mean: {cv_score*100:.2f}%")

results_df = pd.DataFrame(results)
results_df.to_csv('results/reports/voting_classifier_results.csv', index=False)

print("\n" + "="*60)
print("Voting Classifier completed. Results saved to results/reports/voting_classifier_results.csv")
print(results_df[['Dataset', 'Model', 'Accuracy', 'Recall', 'AUC']].to_string(index=False))