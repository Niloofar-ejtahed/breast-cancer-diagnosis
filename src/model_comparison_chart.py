import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# بارگذاری نتایج
df = pd.read_csv('results/reports/full_evaluation_results.csv')

# ایجاد پوشه figures
os.makedirs('results/figures', exist_ok=True)

# دیتاست‌ها
datasets = ['WBCD', 'WDBC', 'Synthetic']
metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']

# رنگ‌ها برای هر مدل
colors = {
    'Logistic Regression': '#FF8C00',  # نارنجی
    'SVM': '#2E8B57',                  # سبز
    'Random Forest': '#1F77B4',        # آبی
    'XGBoost': '#9467BD',              # بنفش
    'Voting Classifier': '#D62728'     # قرمز
}

for dataset in datasets:
    df_subset = df[df['Dataset'] == dataset]
    models = df_subset['Model'].tolist()
    
    # داده‌ها
    data = {metric: [] for metric in metrics}
    for _, row in df_subset.iterrows():
        for metric in metrics:
            data[metric].append(row[metric] * 100)
    
    # ساخت نمودار
    x = np.arange(len(metrics))
    width = 0.15
    n_models = len(models)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, model in enumerate(models):
        values = [data[metric][i] for metric in metrics]
        offset = (i - n_models/2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=model, color=colors.get(model, '#333333'))
        
        # افزودن اعداد روی میله‌ها
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Performance (%)', fontsize=12)
    ax.set_title(f'Model Comparison - {dataset} Dataset', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(50, 105)
    ax.legend(loc='lower right')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(f'results/figures/model_comparison_{dataset}.png', dpi=300)
    plt.close()
    print(f"Saved: results/figures/model_comparison_{dataset}.png")

print("\nAll comparison charts saved successfully.")