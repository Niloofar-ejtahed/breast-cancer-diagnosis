import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

df = pd.read_csv('results/reports/full_evaluation_results.csv')

# فیلتر دیتاست‌های متعادل
df_balanced = df[df['Dataset'].isin(['WBCD', 'WDBC'])]

models = df_balanced['Model'].unique()
metrics = ['Accuracy', 'Recall', 'AUC']

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

colors = ['#1F77B4', '#2E8B57', '#FF8C00', '#9467BD', '#D62728']

for idx, metric in enumerate(metrics):
    ax = axes[idx]
    
    wbcd_values = []
    wdbc_values = []
    
    for model in models:
        wbcd_val = df_balanced[(df_balanced['Dataset'] == 'WBCD') & 
                                (df_balanced['Model'] == model)][metric].values
        wdbc_val = df_balanced[(df_balanced['Dataset'] == 'WDBC') & 
                                (df_balanced['Model'] == model)][metric].values
        
        wbcd_values.append(wbcd_val[0] * 100 if len(wbcd_val) > 0 else 0)
        wdbc_values.append(wdbc_val[0] * 100 if len(wdbc_val) > 0 else 0)
    
    x = np.arange(len(models))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, wbcd_values, width, label='WBCD', color='#1F77B4')
    bars2 = ax.bar(x + width/2, wdbc_values, width, label='WDBC', color='#2E8B57')
    
    for bars in [bars1, bars2]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=7)
    
    ax.set_xlabel('Model', fontsize=11)
    ax.set_ylabel(f'{metric} (%)', fontsize=11)
    ax.set_title(f'{metric} Comparison - Balanced Datasets', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha='right', fontsize=8)
    ax.set_ylim(85, 102)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('results/figures/approach1_balanced.png', dpi=300)
plt.close()
print("Saved: results/figures/approach1_balanced.png")