import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# بارگذاری نتایج
df = pd.read_csv('results/reports/full_evaluation_results.csv')

# محاسبه میانگین هر مدل روی سه دیتاست
metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
mean_df = df.groupby('Model')[metrics].mean() * 100

# رسم نمودار
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(metrics))
width = 0.15
models = mean_df.index.tolist()
colors = ['#FF8C00', '#2E8B57', '#1F77B4', '#9467BD', '#D62728']

for i, model in enumerate(models):
    values = mean_df.loc[model, metrics].values
    offset = (i - len(models)/2 + 0.5) * width
    bars = ax.bar(x + offset, values, width, label=model, color=colors[i])
    
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1f}', ha='center', va='bottom', fontsize=7)

ax.set_xlabel('Metrics', fontsize=12)
ax.set_ylabel('Mean Performance (%)', fontsize=12)
ax.set_title('Mean Performance of Models Across Three Datasets', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(70, 100)
ax.legend(loc='lower right')
ax.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('results/figures/mean_performance_comparison.png', dpi=300)
plt.close()
print("Saved: results/figures/mean_performance_comparison.png")