import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from data_loader import load_wbcd, load_wdbc

os.makedirs('results/figures', exist_ok=True)

datasets = {
    'WBCD': {'loader': load_wbcd, 'target': 'class'},
    'WDBC': {'loader': load_wdbc, 'target': 'diagnosis'}
}

def plot_feature_importance(model, feature_names, title, filename):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title(f"Feature Importance - {title}")
    plt.bar(range(len(importances)), importances[indices], color='teal')
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.xlabel('Features')
    plt.ylabel('Importance Score')
    plt.tight_layout()
    plt.savefig(f'results/figures/{filename}.png', dpi=300)
    plt.close()
    
    print(f"\nTop 10 features for {title}:")
    for i in range(min(10, len(indices))):
        print(f"  {i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")

for name, config in datasets.items():
    print(f"\n{'='*60}")
    print(f"Feature Importance - {name} Dataset")
    print('='*60)
    
    df = config['loader']()
    target = config['target']
    X = df.drop(target, axis=1)
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    feature_names = X.columns.tolist()
    
    plot_feature_importance(rf, feature_names, name, f'feature_importance_{name.lower()}')
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=False)
    importance_df.to_csv(f'results/reports/feature_importance_{name.lower()}.csv', index=False)

print("\nFeature Importance completed. All figures and reports saved.")