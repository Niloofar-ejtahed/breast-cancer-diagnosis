from src.data_loader import load_wbcd, load_wdbc, load_simulated
import sys
import io

# تنظیم encoding برای ترمینال
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

df1 = load_wbcd()
df2 = load_wdbc()
df3 = load_simulated()

print("=== WBCD Columns ===")
print(df1.columns.tolist())

print("\n=== WDBC Columns ===")
print(df2.columns.tolist())

print("\n=== SIMULATED Columns ===")
print(df3.columns.tolist())
print("First row:")
print(df3.iloc[0].to_dict())