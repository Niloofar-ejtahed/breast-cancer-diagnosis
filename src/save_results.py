import pandas as pd
import os

def save_class_distribution(df, name, folder='results/reports/'):
    """
    ذخيره سازي توزيع كلاس هاي هر ديتاست
    """
    os.makedirs(folder, exist_ok=True)
    
    if 'class' in df.columns:
        target = 'class'
    elif 'diagnosis' in df.columns:
        target = 'diagnosis'
    else:
        print(f"Warning: target column not found in {name}")
        return
    
    dist = df[target].value_counts().reset_index()
    dist.columns = ['Class', 'Count']
    dist['Percentage'] = (dist['Count'] / len(df) * 100).round(2)
    
    filename = f"{folder}{name}_class_distribution.csv"
    dist.to_csv(filename, index=False)
    print(f"Saved: {filename}")
    
    return dist

def save_dataset_summary(df, name, folder='results/reports/'):
    """
    ذخيره سازي خلاصه آماري ديتاست
    """
    os.makedirs(folder, exist_ok=True)
    
    summary = df.describe().round(3)
    
    filename = f"{folder}{name}_summary.csv"
    summary.to_csv(filename)
    print(f"Saved: {filename}")
    
    return summary

def save_all_reports():
    """
    ذخيره سازي همه گزارش ها براي هر سه ديتاست
    """
    from data_loader import load_wbcd, load_wdbc, load_simulated
    
    datasets = {
        'wbcd': load_wbcd(),
        'wdbc': load_wdbc(),
        'simulated': load_simulated()
    }
    
    print("=" * 50)
    print("Saving dataset reports")
    print("=" * 50)
    
    for name, df in datasets.items():
        print(f"\n{name.upper()}")
        save_class_distribution(df, name)
        save_dataset_summary(df, name)
    
    print("\nAll reports saved to results/reports/")

if __name__ == "__main__":
    save_all_reports()