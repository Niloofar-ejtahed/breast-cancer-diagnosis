import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

df = pd.read_csv('results/reports/full_evaluation_results.csv')

datasets = ['WBCD', 'WDBC', 'Synthetic']
models = df['Model'].unique()

# استخراج AUC برای هر مدل و هر دیتاست
auc_data = {}
for model in models:
    auc_data[model] = []
    for dataset in datasets:
        subset = df[(df['Dataset'] == dataset) & (df['Model'] == model)]
        auc_data[model].append(subset['AUC'].values[0] * 100 if len(subset) > 0 else 0)

# نمودار خطی
fig, ax = plt.subplots(figsize=(11, 6))

markers = ['o', 's', '^', 'D', 'v']
colors = ['#FF8C00', '#2E8B57', '#1F77B4', '#9467BD', '#D62728']

for i, model in enumerate(models):
    ax.plot(datasets, auc_data[model], marker=markers[i], color=colors[i],
            label=model, linewidth=2.5, markersize=10)
    
    for j, val in enumerate(auc_data[model]):
        ax.text(j, val + 0.15, f'{val:.1f}', ha='center', fontsize=9, fontweight='bold')

ax.set_xlabel('Dataset', fontsize=12)
ax.set_ylabel('AUC (%)', fontsize=12)
ax.set_title('AUC Comparison Across Three Datasets - Final Model Selection', fontsize=13)
ax.set_ylim(87, 101)
ax.legend(loc='lower right')
ax.grid(linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('results/figures/final_model_selection.png', dpi=300)
plt.close()
print("Saved: results/figures/final_model_selection.png")