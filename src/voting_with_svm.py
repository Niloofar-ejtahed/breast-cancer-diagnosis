import pandas as pd
import time
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from data_loader import load_wbcd, load_wdbc, load_simulated

datasets = {
    'WBCD': {'loader': load_wbcd, 'target': 'class'},
    'WDBC': {'loader': load_wdbc, 'target': 'diagnosis'},
    'Synthetic': {'loader': load_simulated, 'target': 'هدف'}
}

def evaluate_voting(X_train, X_test, y_train, y_test, scaler, voting_clf, name):
    start = time.time()
    voting_clf.fit(X_train, y_train)
    train_time = time.time() - start
    
    y_pred = voting_clf.predict(X_test)
    y_proba = voting_clf.predict_proba(X_test)[:, 1]
    
    return {
        'Dataset': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1': f1_score(y_test, y_pred),
        'AUC': roc_auc_score(y_test, y_proba),
        'Train Time': train_time
    }

results = []

for name, config in datasets.items():
    print(f"\n{'='*60}")
    print(f"Voting Comparison on {name}")
    print('='*60)
    
    df = config['loader']()
    target = config['target']
    X = df.drop(target, axis=1)
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # مدل‌های پایه
    lr = LogisticRegression(C=1, solver='lbfgs', max_iter=1000, random_state=42)
    rf = RandomForestClassifier(n_estimators=50, max_depth=None, min_samples_split=2, random_state=42)
    xgb = XGBClassifier(learning_rate=0.1, max_depth=6, n_estimators=50, subsample=0.8, random_state=42, eval_metric='logloss')
    svm = SVC(C=1, gamma='scale', kernel='rbf', probability=True, random_state=42)
    
    # Voting بدون SVM
    voting_no_svm = VotingClassifier(estimators=[
        ('LR', lr), ('RF', rf), ('XGB', xgb)
    ], voting='soft')
    
    # Voting با SVM
    voting_with_svm = VotingClassifier(estimators=[
        ('LR', lr), ('SVM', svm), ('RF', rf), ('XGB', xgb)
    ], voting='soft')
    
    # ارزیابی
    res_no_svm = evaluate_voting(X_train_scaled, X_test_scaled, y_train, y_test, scaler, voting_no_svm, name)
    res_with_svm = evaluate_voting(X_train_scaled, X_test_scaled, y_train, y_test, scaler, voting_with_svm, name)
    
    res_no_svm['Voting Type'] = 'Without SVM'
    res_with_svm['Voting Type'] = 'With SVM'
    
    results.append(res_no_svm)
    results.append(res_with_svm)
    
    print(f"Without SVM: Accuracy={res_no_svm['Accuracy']:.4f}, Recall={res_no_svm['Recall']:.4f}, AUC={res_no_svm['AUC']:.4f}, Time={res_no_svm['Train Time']:.3f}s")
    print(f"With SVM   : Accuracy={res_with_svm['Accuracy']:.4f}, Recall={res_with_svm['Recall']:.4f}, AUC={res_with_svm['AUC']:.4f}, Time={res_with_svm['Train Time']:.3f}s")

# جمع‌بندی نهایی
df_results = pd.DataFrame(results)
print("\n\n" + "="*60)
print("SUMMARY - Voting with and without SVM")
print("="*60)
print(df_results[['Dataset', 'Voting Type', 'Accuracy', 'Recall', 'AUC', 'Train Time']].to_string(index=False))