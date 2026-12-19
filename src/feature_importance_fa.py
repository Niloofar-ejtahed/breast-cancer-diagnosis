import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import io
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from data_loader import load_wbcd, load_wdbc

# تنظیم encoding ترمینال
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

os.makedirs('results/figures', exist_ok=True)

# تنظیم فونت فارسی
plt.rcParams['font.family'] = 'Tahoma'
plt.rcParams['axes.unicode_minus'] = False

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

def plot_feature_importance(dataset_name, loader, target, feature_names_map, filename, top_n=10):
    print(f"\nProcessing {dataset_name}...")
    
    df = loader()
    X = df.drop(target, axis=1)
    y = df[target]
    
    X = X.rename(columns=feature_names_map)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    importances = rf.feature_importances_
    feature_names = X.columns.tolist()
    
    indices = np.argsort(importances)[::-1][:top_n]
    sorted_importances = importances[indices]
    sorted_names = [feature_names[i] for i in indices]
    
    plt.figure(figsize=(10, 7))
    bars = plt.barh(range(len(sorted_importances)), sorted_importances[::-1], color='#1F77B4')
    
    for i, (bar, val) in enumerate(zip(bars, sorted_importances[::-1])):
        plt.text(val + 0.003, bar.get_y() + bar.get_height()/2,
                 f'{val:.4f}', va='center', fontsize=9)
    
    plt.yticks(range(len(sorted_names)), sorted_names[::-1])
    plt.xlabel('میزان اهمیت', fontsize=12)
    plt.ylabel('ویژگی', fontsize=12)
    plt.title(f'اهمیت ویژگی‌ها - دیتاست {dataset_name}', fontsize=13)
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f'results/figures/{filename}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: results/figures/{filename}.png")
    
    # ذخیره در CSV به جای چاپ در ترمینال
    importance_df = pd.DataFrame({
        'Feature': sorted_names,
        'Importance': sorted_importances
    })
    importance_df.to_csv(f'results/reports/feature_importance_{dataset_name.lower()}_fa.csv', 
                          index=False, encoding='utf-8-sig')
    print(f"Saved: results/reports/feature_importance_{dataset_name.lower()}_fa.csv")

plot_feature_importance(
    dataset_name='WBCD',
    loader=load_wbcd,
    target='class',
    feature_names_map=wbcd_feature_names,
    filename='feature_importance_wbcd_fa'
)

plot_feature_importance(
    dataset_name='WDBC',
    loader=load_wdbc,
    target='diagnosis',
    feature_names_map=wdbc_feature_names,
    filename='feature_importance_wdbc_fa'
)

print("\nFeature Importance completed.")