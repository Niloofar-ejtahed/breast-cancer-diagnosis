import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# بارگذاری نتایج
df = pd.read_csv('results/reports/full_evaluation_results.csv')

# دیتاست‌ها و مدل‌ها
datasets = ['WBCD', 'WDBC', 'Synthetic']
models = df['Model'].unique()

# استخراج AUC برای هر مدل و هر دیتاست
auc_data = {}
for model in models:
    auc_data[model] = []
    for dataset in datasets:
        subset = df[(df['Dataset'] == dataset) & (df['Model'] == model)]
        auc_data[model].append(subset['AUC'].values[0] * 100 if len(subset) > 0 else 0)

# رسم نمودار
fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(datasets))
width = 0.15
colors = ['#FF8C00', '#2E8B57', '#1F77B4', '#9467BD', '#D62728']

for i, model in enumerate(models):
    offset = (i - len(models)/2 + 0.5) * width
    bars = ax.bar(x + offset, auc_data[model], width, label=model, color=colors[i])
    
    for bar, val in zip(bars, auc_data[model]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=8)

ax.set_xlabel('Dataset', fontsize=12)
ax.set_ylabel('AUC (%)', fontsize=12)
ax.set_title('AUC Comparison Across Three Datasets', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(datasets)
ax.set_ylim(80, 105)
ax.legend(loc='lower right')
ax.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('results/figures/auc_comparison.png', dpi=300)
plt.close()
print("Saved: results/figures/auc_comparison.png")