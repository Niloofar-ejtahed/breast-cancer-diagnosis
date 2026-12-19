import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import os

from data_loader import load_wbcd, load_wdbc, load_simulated

os.makedirs('results/figures', exist_ok=True)

datasets = {
    'WDBC': {'loader': load_wdbc, 'target': 'diagnosis'},
    # می‌توانید WBCD و Synthetic را هم اضافه کنید
}

def shap_analysis(dataset_name, config):
    print(f"\n{'='*60}")
    print(f"SHAP Analysis - {dataset_name}")
    print('='*60)
    
    df = config['loader']()
    target = config['target']
    X = df.drop(target, axis=1)
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_scaled)
    
    shap.summary_plot(shap_values, X_test_scaled, feature_names=X.columns, show=False)
    plt.tight_layout()
    plt.savefig(f'results/figures/shap_summary_{dataset_name.lower()}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  SHAP summary plot saved for {dataset_name}")
    
    # نمایش یک نمونه پیش‌بینی خاص
    sample_idx = 0
    sample_pred = model.predict_proba(X_test_scaled[sample_idx:sample_idx+1])[0][1]
    print(f"\n  Sample Prediction: {sample_pred:.2%} probability of Malignant")
    
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[1][sample_idx],
            base_values=explainer.expected_value[1],
            data=X_test_scaled[sample_idx],
            feature_names=X.columns
        ),
        show=False
    )
    plt.savefig(f'results/figures/shap_waterfall_{dataset_name.lower()}.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("  SHAP waterfall plot saved for sample prediction")

if __name__ == "__main__":
    for name, config in datasets.items():
        shap_analysis(name, config)
    print("\nSHAP analysis completed.")