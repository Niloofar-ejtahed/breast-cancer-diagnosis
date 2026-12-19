import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import io

# تنظیم encoding برای ترمینال
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from data_loader import load_wbcd, load_wdbc, load_simulated

# ایجاد پوشه figures
os.makedirs('results/figures', exist_ok=True)

# بارگذاری دیتاست‌ها
print("Loading datasets...")
df_wbcd = load_wbcd()
df_wdbc = load_wdbc()
df_sim = load_simulated()

datasets = {
    'WBCD': df_wbcd,
    'WDBC': df_wdbc,
    'Synthetic': df_sim
}

target_cols = {
    'WBCD': 'class',
    'WDBC': 'diagnosis',
    'Synthetic': 'هدف'
}

# 1. توزیع کلاس‌ها
print("\n1. Class Distribution...")
for name, df in datasets.items():
    target = target_cols[name]
    plt.figure(figsize=(6, 4))
    sns.countplot(x=target, data=df, hue=target, palette=['green', 'red'], legend=False)
    plt.title(f'Class Distribution - {name}')
    plt.xlabel('Class (0=Benign/Healthy, 1=Malignant/Patient)')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(f'results/figures/class_distribution_{name}.png', dpi=300)
    plt.close()
    print(f"  {name} saved.")

# 2. Heatmap همبستگی برای WBCD و WDBC
print("\n2. Correlation Heatmaps...")
for name in ['WBCD', 'WDBC']:
    df = datasets[name]
    target = target_cols[name]
    features_df = df.drop(target, axis=1)
    
    # اگر تعداد ویژگی‌ها زیاد باشه، فقط 15 ویژگی اول رو نشون بده
    if features_df.shape[1] > 15:
        features_df = features_df.iloc[:, :15]
    
    corr = features_df.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap='coolwarm', annot=False, fmt='.2f')
    plt.title(f'Correlation Matrix (first 15 features) - {name}')
    plt.tight_layout()
    plt.savefig(f'results/figures/correlation_matrix_{name}.png', dpi=300)
    plt.close()
    print(f"  {name} saved.")

# 3. Boxplot برای WBCD
print("\n3. Boxplots for WBCD features...")
df = datasets['WBCD']
target = target_cols['WBCD']
features = [col for col in df.columns if col != target]
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
axes = axes.flatten()
for i, col in enumerate(features):
    if i < 9:
        sns.boxplot(data=df, x=target, y=col, hue=target, palette=['green', 'red'], legend=False, ax=axes[i])
        axes[i].set_title(col)
plt.tight_layout()
plt.savefig('results/figures/boxplots_wbcd.png', dpi=300)
plt.close()
print("  WBCD boxplots saved.")

# 4. Boxplot برای WDBC (10 ویژگی اول)
print("\n4. Boxplots for WDBC (first 10 features)...")
df = datasets['WDBC']
target = target_cols['WDBC']
features = [col for col in df.columns if col != target][:10]
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
axes = axes.flatten()
for i, col in enumerate(features):
    sns.boxplot(data=df, x=target, y=col, hue=target, palette=['green', 'red'], legend=False, ax=axes[i])
    axes[i].set_title(col[:20])
plt.tight_layout()
plt.savefig('results/figures/boxplots_wdbc.png', dpi=300)
plt.close()
print("  WDBC boxplots saved.")

print("\nEDA Complete! All figures saved to results/figures/")