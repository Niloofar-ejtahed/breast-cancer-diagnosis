import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# داده‌های قبل از SMOTE
before = pd.read_csv('results/reports/synthetic_model_results.csv')
# داده‌های بعد از SMOTE
after = pd.read_csv('results/reports/synthetic_smote_results.csv')

# استخراج Recall
models = before['Model'].tolist()
recall_before = before['Recall'].values * 100
recall_after = after['Recall'].values * 100

x = np.arange(len(models))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

bars1 = ax.bar(x - width/2, recall_before, width, label='Before SMOTE', color='#D62728')
bars2 = ax.bar(x + width/2, recall_after, width, label='After SMOTE', color='#2E8B57')

for bars in [bars1, bars2]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=9)

ax.set_xlabel('Model', fontsize=12)
ax.set_ylabel('Recall (%)', fontsize=12)
ax.set_title('Recall Comparison Before and After SMOTE - Imbalanced Dataset', fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=15, ha='right')
ax.set_ylim(40, 100)
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.5)

# افزودن فلش برای نشان دادن بهبود
for i in range(len(models)):
    improvement = recall_after[i] - recall_before[i]
    if improvement > 0:
        ax.annotate(f'+{improvement:.1f}%', 
                    xy=(x[i] + width/2, recall_after[i]),
                    xytext=(x[i] + width/2, recall_after[i] + 8),
                    ha='center', fontsize=8, color='green', fontweight='bold')

plt.tight_layout()
plt.savefig('results/figures/approach2_imbalanced.png', dpi=300)
plt.close()
print("Saved: results/figures/approach2_imbalanced.png")