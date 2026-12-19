# ============================================
# شبیه‌سازی داده‌های سرطان پستان بر اساس مقاله پایه
# ============================================

import sys
import io
import numpy as np
import pandas as pd
from scipy.stats import truncnorm
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

# تنظیم کدگذاری برای کنسول ویندوز
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ============================================
# 1. تنظیم Seed برای تکرارپذیری
# ============================================
np.random.seed(42)

# ============================================
# 2. پارامترهای اصلی دیتاست (از مقاله)
# ============================================
N_SAMPLES = 5208
N_FEATURES = 26
RATIO_POSITIVE = 0.2732  # 27.32% مبتلا

# ============================================
# 3. تولید متغیر هدف (کلاس) با نسبت نامتوازن
# ============================================
y = np.random.choice([0, 1], size=N_SAMPLES, p=[1-RATIO_POSITIVE, RATIO_POSITIVE])
n_positive = np.sum(y)
n_negative = N_SAMPLES - n_positive

print(f"Total samples: {N_SAMPLES}")
print(f"   - Positive (class 1): {n_positive} ({n_positive/N_SAMPLES*100:.2f}%)")
print(f"   - Negative (class 0): {n_negative} ({n_negative/N_SAMPLES*100:.2f}%)")

# ============================================
# 4. تولید ۴ ویژگی عددی صحیح با توزیع نرمال بریده‌شده
# ============================================
def truncated_normal(mean, std, low, high, size):
    """تولید اعداد از توزیع نرمال بریده‌شده در بازه مشخص"""
    a, b = (low - mean) / std, (high - mean) / std
    return truncnorm.rvs(a, b, loc=mean, scale=std, size=size).astype(int)

# پارامترهای هر ویژگی (از جدول ۴)
features_numeric = {
    'age_menarche': {'mean': 13.208, 'std': 1.462, 'low': 9, 'high': 18, 'persian': 'سن_اولین_قاعدگی'},
    'age_first_pregnancy': {'mean': 21.849, 'std': 5.004, 'low': 12, 'high': 47, 'persian': 'سن_اولین_بارداری'},
    'parity': {'mean': 2.268, 'std': 1.953, 'low': 0, 'high': 13, 'persian': 'تعداد_بارداری'},
    'age_menopause': {'mean': 47.530, 'std': 5.115, 'low': 13, 'high': 59, 'persian': 'سن_یائسگی'}
}

# ایجاد دیتافریم برای ویژگی‌های عددی
df_numeric = pd.DataFrame()

for name, params in features_numeric.items():
    mean_shift = np.random.uniform(-0.5, 0.5)
    
    values = np.zeros(N_SAMPLES, dtype=int)
    for i in range(N_SAMPLES):
        if y[i] == 1:
            mean_adj = params['mean'] + mean_shift
        else:
            mean_adj = params['mean'] - mean_shift
        
        a, b = (params['low'] - mean_adj) / params['std'], (params['high'] - mean_adj) / params['std']
        values[i] = int(truncnorm.rvs(a, b, loc=mean_adj, scale=params['std'], size=1)[0])
    
    df_numeric[params['persian']] = values

print("\nNumeric features statistics:")
print(df_numeric.describe())

# ============================================
# 5. تولید ۲۰ ویژگی دودویی (Yes/No) با احتمالات متفاوت
# ============================================
binary_features = [
    'history_benign_breast_disease',
    'history_ovarian_cancer',
    'history_colorectal_cancer',
    'history_other_cancers',
    'family_history_first_degree',
    'family_history_second_degree',
    'mutated_genes',
    'ionizing_radiation',
    'oral_contraceptives',
    'fertility_drugs',
    'chemotherapy_history',
    'high_bmi',
    'dense_breast_tissue',
    'tubal_ligation',
    'poor_diet',
    'alcohol_consumption',
    'smoking',
    'physical_inactivity',
    'unhealthy_occupation',
    'poor_sleep'
]

binary_persian = [
    'سابقه_فردی_ابتلا_به_بیماری_خوش_خیم_پستان',
    'سابقه_فردی_ابتلا_به_سرطان_تخمدان',
    'سابقه_فردی_ابتلا_به_سرطان_روده',
    'سابقه_فردی_ابتلا_به_سایر_سرطان_ها',
    'سابقه_سرطان_پستان_در_وابستگان_درجه_اول',
    'سابقه_سرطان_پستان_در_وابستگان_درجه_دوم',
    'کشف_ژن_های_جهش_یافته',
    'سابقه_تابش_یونیزه_کننده',
    'مصرف_داروهای_ضدباروری',
    'مصرف_داروهای_باروری',
    'سابقه_شیمی_درمانی',
    'شاخص_توده_بدنی_بالا',
    'بافت_متراکم_پستان',
    'عقیم_سازی_توبکتومی',
    'رژیم_غذایی_نامناسب',
    'نوشیدن_الکل',
    'مصرف_دخانیات',
    'فعالیت_جسمانی_نامنظم_یا_بی_تحرکی',
    'شغل_نامناسب',
    'خواب_نامناسب'
]

np.random.seed(123)
df_binary = pd.DataFrame()

for idx, feature in enumerate(binary_features):
    prob_positive = np.random.uniform(0.25, 0.55)
    prob_negative = prob_positive - np.random.uniform(0.05, 0.25)
    prob_negative = max(0.05, prob_negative)
    
    values = np.zeros(N_SAMPLES, dtype=int)
    for i in range(N_SAMPLES):
        if y[i] == 1:
            values[i] = np.random.choice([0, 1], p=[1-prob_positive, prob_positive])
        else:
            values[i] = np.random.choice([0, 1], p=[1-prob_negative, prob_negative])
    
    df_binary[binary_persian[idx]] = values

print("\n20 binary features simulated.")

# ============================================
# 6. تولید ۲ ویژگی چندمقداری (Categorical)
# ============================================
causes = ['Hormonal therapy', 'Bilateral oophorectomy']
prob_causes = [0.65, 0.35]
cause_values = np.random.choice(causes, size=N_SAMPLES, p=prob_causes)
df_binary['علت_یائسگی'] = cause_values

biopsy = ['High', 'Low']
prob_biopsy = [0.3, 0.7]
biopsy_values = np.random.choice(biopsy, size=N_SAMPLES, p=prob_biopsy)
df_binary['تعداد_زیاد_بیوپسی_های_قبلی_پستان'] = biopsy_values

print("2 categorical features simulated.")

# ============================================
# 7. ترکیب همه ویژگی‌ها
# ============================================
df_all = pd.concat([df_numeric, df_binary], axis=1)
df_all['هدف'] = y

# ============================================
# 8. استانداردسازی ۴ ویژگی عددی
# ============================================
scaler = StandardScaler()
numeric_cols = ['سن_اولین_قاعدگی', 'سن_اولین_بارداری', 'تعداد_بارداری', 'سن_یائسگی']
df_all[numeric_cols] = scaler.fit_transform(df_all[numeric_cols])

print("\nNumeric features standardized.")

# ============================================
# 9. ذخیره داده‌ها در فایل CSV
# ============================================
df_all.to_csv('data_breast_cancer_simulated.csv', index=False, encoding='utf-8-sig')
print("\nData saved to 'data_breast_cancer_simulated.csv'")

# ============================================
# 10. بررسی داده‌های شبیه‌سازی‌شده
# ============================================
print("\n" + "="*60)
print("Simulation Summary")
print("="*60)
print(f"\nTotal records: {len(df_all)}")
print(f"Total features: {len(df_all.columns) - 1}")
print(f"Positive ratio: {df_all['هدف'].mean()*100:.2f}%")
print(f"\nFirst 5 rows:")
print(df_all.head())

# ============================================
# 11. اجرای الگوریتم‌ها برای تأیید نتایج
# ============================================
print("\n" + "="*60)
print("Running Classification Algorithms")
print("="*60)

X = df_all.drop('هدف', axis=1)
y = df_all['هدف']

X_encoded = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.3, random_state=42, stratify=y
)

models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42),
    'SVM': SVC(random_state=42)
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results.append({
        'Algorithm': name,
        'Accuracy': acc * 100,
        'Precision': prec * 100,
        'Recall': rec * 100,
        'F1 Score': f1 * 100
    })

df_results = pd.DataFrame(results)
print("\nResults on simulated data:")
print(df_results.to_string(index=False))

print("\nPaper Table 5 for comparison:")
print("""
Method         Accuracy  Precision  Recall   F1 Score
Decision Tree  92.50     96.64      95.01    95.25
Random Forest  94.75     97.26      95.19    96.29
SVM            91.16     95.59      93.43    94.14
""")

# ============================================
# 12. رسم نمودار مقایسه‌ای
# ============================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for idx, col in enumerate(numeric_cols):
    original_data = df_all[col]
    
    axes[idx].hist(original_data[y==0], bins=30, alpha=0.5, label='Negative', color='blue')
    axes[idx].hist(original_data[y==1], bins=30, alpha=0.5, label='Positive', color='red')
    axes[idx].set_title(f'Distribution of {col}')
    axes[idx].legend()

plt.tight_layout()
plt.savefig('numeric_features_distribution.png', dpi=300)
plt.show()

print("\nNumeric features distribution plot saved.")

print("\n" + "="*60)
print("Simulation completed successfully!")
print("="*60)