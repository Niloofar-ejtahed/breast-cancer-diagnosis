import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_wbcd, load_wdbc
from models import prepare_data, compare_models

def main():
    print("=" * 60)
    print("BREAST CANCER DIAGNOSIS - THESIS PROJECT")
    print("=" * 60)
    
    # 1. بارگذاری دیتاست اول (WBCD)
    print("\n[1] Loading WBCD dataset (9 features)...")
    df_wbcd = load_wbcd()
    print(f"Shape: {df_wbcd.shape}")
    print(f"Class distribution: {df_wbcd['class'].value_counts().to_dict()}")
    
    # 2. آمادهسازی دیتاست اول
    print("\n[2] Preparing WBCD data...")
    X_train, X_test, y_train, y_test, _ = prepare_data(df_wbcd, 'class')
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    # 3. اجرای مدلها روی دیتاست اول
    print("\n[3] Comparing models on WBCD...")
    results_wbcd = compare_models(X_train, X_test, y_train, y_test)
    
    # 4. بارگذاری دیتاست دوم (WDBC)
    print("\n" + "=" * 60)
    print("\n[4] Loading WDBC dataset (30 features)...")
    df_wdbc = load_wdbc()
    print(f"Shape: {df_wdbc.shape}")
    print(f"Class distribution: {df_wdbc['diagnosis'].value_counts().to_dict()}")
    
    # 5. آمادهسازی دیتاست دوم
    print("\n[5] Preparing WDBC data...")
    X_train, X_test, y_train, y_test, _ = prepare_data(df_wdbc, 'diagnosis')
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    # 6. اجرای مدلها روی دیتاست دوم
    print("\n[6] Comparing models on WDBC...")
    results_wdbc = compare_models(X_train, X_test, y_train, y_test)
    
    print("\n" + "=" * 60)
    print("ALL TESTS COMPLETED SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    main()