import pandas as pd
import os

def load_wbcd():
    """
    بارگذاری دیتاست WBCD (۹ ویژگی) از پوشهی raw
    بازگشت: دیتافریم پاکسازی شده
    """
    columns = [
        'id', 'clump_thickness', 'uniformity_cell_size',
        'uniformity_cell_shape', 'marginal_adhesion',
        'single_epithelial_cell_size', 'bare_nuclei',
        'bland_chromatin', 'normal_nucleoli', 'mitoses', 'class'
    ]
    
    df = pd.read_csv('data/raw/breast-cancer-wisconsin.data', 
                     names=columns, na_values='?')
    
    # پاکسازی
    df['bare_nuclei'] = df['bare_nuclei'].fillna(df['bare_nuclei'].median())
    df = df.drop('id', axis=1)
    df['class'] = df['class'].map({2: 0, 4: 1})
    
    return df


def load_wdbc():
    """
    بارگذاری دیتاست WDBC (۳۰ ویژگی) از پوشهی raw
    بازگشت: دیتافریم پاکسازی شده
    """
    # در این فایل، ستون اول = id، ستون دوم = diagnosis، و بقیه ۳۰ ویژگی هستند
    columns = ['id', 'diagnosis'] + [f'feature_{i}' for i in range(1, 31)]
    
    df = pd.read_csv('data/raw/wdbc.data', names=columns)
    
    # تبدیل تشخیص: M = 1 (بدخیم), B = 0 (خوشخیم)
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
    
    # حذف ستون id
    df = df.drop('id', axis=1)
    
    return df


def load_simulated():
    """
    بارگذاری دیتاست شبیه‌سازی‌شده از پوشه processed
    بازگشت: دیتافریم پاکسازی شده با تمام ویژگی‌های عددی
    """
    df = pd.read_csv('data/processed/data_breast_cancer_simulated.csv')
    
    # تبدیل ستون‌های categorical به عددی
    # ستون 'علت_یائسگی' (Hormonal therapy / Bilateral oophorectomy)
    if 'علت_یائسگی' in df.columns:
        df['علت_یائسگی'] = df['علت_یائسگی'].map({
            'Hormonal therapy': 0,
            'Bilateral oophorectomy': 1
        }).fillna(0)
    
    # ستون 'تعداد_زیاد_بیوپسی_های_قبلی_پستان' (High / Low)
    if 'تعداد_زیاد_بیوپسی_های_قبلی_پستان' in df.columns:
        df['تعداد_زیاد_بیوپسی_های_قبلی_پستان'] = df['تعداد_زیاد_بیوپسی_های_قبلی_پستان'].map({
            'Low': 0,
            'High': 1
        }).fillna(0)
    
    # تبدیل سایر ستون‌های categorical (در صورت وجود)
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = pd.Categorical(df[col]).codes
    
    return df

if __name__ == "__main__":
    print("Testing data loaders...")
    
    df1 = load_wbcd()
    print(f"WBCD: {df1.shape}, class distribution: {df1['class'].value_counts().to_dict()}")
    
    df2 = load_wdbc()
    print(f"WDBC: {df2.shape}, class distribution: {df2['diagnosis'].value_counts().to_dict()}")
    
    df3 = load_simulated()
    print(f"Simulated: {df3.shape}, class distribution: {df3['class'].value_counts().to_dict()}")