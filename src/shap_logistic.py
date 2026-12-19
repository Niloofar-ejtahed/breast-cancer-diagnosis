import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from data_loader import load_wbcd, load_wdbc, load_simulated

os.makedirs('results/figures', exist_ok=True)

# ============================================
# تنظیم فونت فارسی
# ============================================
plt.rcParams['font.family'] = 'Tahoma'
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# نقشه‌برداری نام ویژگی‌های WBCD
# ============================================
wbcd_feature_names = {
    'clump_thickness': 'ضخامت توده',
    'uniformity_cell_size': 'یکنواختی اندازه سلول',
    'uniformity_cell_shape': 'یکنواختی شکل سلول',
    'marginal_adhesion': 'چسبندگی حاشیه‌ای',
    'single_epithelial_cell_size': 'اندازه سلول‌های اپیتلیال',
    'bare_nuclei': 'هسته‌های لخت',
    'bland_chromatin': 'کروماتین یکنواخت',
    'normal_nucleoli': 'هستک‌های طبیعی',
    'mitoses': 'تعداد میتوزها'
}

# ============================================
# نقشه‌برداری نام ویژگی‌های WDBC
# ============================================
wdbc_feature_names = {
    'feature_1': 'شعاع میانگین',
    'feature_2': 'بافت میانگین',
    'feature_3': 'محیط میانگین',
    'feature_4': 'مساحت میانگین',
    'feature_5': 'صافی میانگین',
    'feature_6': 'فشردگی میانگین',
    'feature_7': 'تقعر میانگین',
    'feature_8': 'نقاط مقعر میانگین',
    'feature_9': 'تقارن میانگین',
    'feature_10': 'بعد فراکتال میانگین',
    'feature_11': 'خطای استاندارد شعاع',
    'feature_12': 'خطای استاندارد بافت',
    'feature_13': 'خطای استاندارد محیط',
    'feature_14': 'خطای استاندارد مساحت',
    'feature_15': 'خطای استاندارد صافی',
    'feature_16': 'خطای استاندارد فشردگی',
    'feature_17': 'خطای استاندارد تقعر',
    'feature_18': 'خطای استاندارد نقاط مقعر',
    'feature_19': 'خطای استاندارد تقارن',
    'feature_20': 'خطای استاندارد بعد فراکتال',
    'feature_21': 'بدترین شعاع',
    'feature_22': 'بدترین بافت',
    'feature_23': 'بدترین محیط',
    'feature_24': 'بدترین مساحت',
    'feature_25': 'بدترین صافی',
    'feature_26': 'بدترین فشردگی',
    'feature_27': 'بدترین تقعر',
    'feature_28': 'بدترین نقاط مقعر',
    'feature_29': 'بدترین تقارن',
    'feature_30': 'بدترین بعد فراکتال'
}

# ============================================
# تعریف دیتاست‌ها
# ============================================
datasets = {
    'WBCD': {'loader': load_wbcd, 'target': 'class', 'names': wbcd_feature_names},
    'WDBC': {'loader': load_wdbc, 'target': 'diagnosis', 'names': wdbc_feature_names},
    'Synthetic': {'loader': load_simulated, 'target': 'هدف', 'names': None}
}

# ============================================
# اجرای SHAP
# ============================================
for name, config in datasets.items():
    print(f"\nProcessing {name} dataset...")
    
    df = config['loader']()
    target = config['target']
    X = df.drop(target, axis=1)
    y = df[target]
    
    # تغییر نام ویژگی‌ها به فارسی
    if config['names'] is not None:
        X = X.rename(columns=config['names'])
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LogisticRegression(C=1, solver='lbfgs', max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    explainer = shap.LinearExplainer(model, X_train_scaled)
    shap_values = explainer.shap_values(X_test_scaled)
    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test_scaled, feature_names=X.columns, show=False)
    plt.tight_layout()
    plt.savefig(f'results/figures/shap_summary_logistic_{name.lower()}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: results/figures/shap_summary_logistic_{name.lower()}.png")

print("\nSHAP analysis completed.")