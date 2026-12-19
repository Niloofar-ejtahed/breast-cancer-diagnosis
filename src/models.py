import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

def prepare_data(df, target_col):
    """
    آمادهسازی داده: جدا کردن ویژگیها و هدف، تقسیم و نرمالسازی
    """
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X_train

def train_and_evaluate(X_train, X_test, y_train, y_test, model_name='logistic'):
    """
    آموزش و ارزیابی مدلهای مختلف
    """
    if model_name == 'logistic':
        model = LogisticRegression(random_state=42, max_iter=1000)
    elif model_name == 'random_forest':
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    elif model_name == 'xgboost':
        model = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
    else:
        raise ValueError("model_name must be 'logistic', 'random_forest', or 'xgboost'")
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Benign', 'Malignant'])
    
    return {
        'model': model,
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'classification_report': report,
        'predictions': y_pred
    }

def compare_models(X_train, X_test, y_train, y_test):
    """
    مقایسهی هر سه مدل روی یک دیتاست
    """
    results = {}
    
    for model_name in ['logistic', 'random_forest', 'xgboost']:
        print(f"\n{'='*50}")
        print(f"Training {model_name.upper()}...")
        print('='*50)
        result = train_and_evaluate(X_train, X_test, y_train, y_test, model_name)
        results[model_name] = result
        print(f"Accuracy: {result['accuracy']*100:.2f}%")
        print("Confusion Matrix:")
        print(result['confusion_matrix'])
        print("Classification Report:")
        print(result['classification_report'])
    
    return results

if __name__ == "__main__":
    print("This file contains functions for model training and evaluation.")