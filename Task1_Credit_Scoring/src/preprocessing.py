import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(csv_path, test_size=0.2, random_seed=42):
    # Load raw data
    df = pd.read_csv(csv_path)
    
    # 1. Feature Engineering
    # Debt to Income Ratio
    df['Debt_to_Income_Ratio'] = df['Total_Debt'] / df['Annual_Income']
    
    # Risk Score: A composite metric based on utilization, defaults, and late payments
    # Normalize components to standard ranges before combining
    df['Risk_Score'] = (
        df['Credit_Card_Utilization'] * 0.4 + 
        (df['Payment_Delay_Days'] / 120.0) * 0.3 + 
        df['Prior_Defaults'] * 0.3
    )
    
    # Open accounts per age (financial maturity representation)
    df['Accounts_Per_Year_Of_Age'] = df['Open_Credit_Lines'] / (df['Age'] - 17)
    
    # Define features (X) and target (y)
    feature_cols = [
        'Age', 'Annual_Income', 'Total_Debt', 'Credit_Card_Utilization', 
        'Payment_Delay_Days', 'Open_Credit_Lines', 'Prior_Defaults',
        'Debt_to_Income_Ratio', 'Risk_Score', 'Accounts_Per_Year_Of_Age'
    ]
    target_col = 'Creditworthiness'
    
    X = df[feature_cols]
    y = df[target_col]
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed, stratify=y
    )
    
    # Scale numerical features
    scaler = StandardScaler()
    
    # Fit on training set and transform both train and test
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), 
        columns=feature_cols, 
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), 
        columns=feature_cols, 
        index=X_test.index
    )
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_cols

if __name__ == "__main__":
    import os
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "credit_data.csv")
    if os.path.exists(csv_path):
        X_train, X_test, y_train, y_test, scaler, features = load_and_preprocess_data(csv_path)
        print("Data loaded and preprocessed successfully!")
        print(f"X_train shape: {X_train.shape}")
        print(f"X_test shape: {X_test.shape}")
        print("Engineered Features:", features[-3:])
        print("\nPreprocessed training sample:")
        print(X_train.head(2))
    else:
        print(f"Dataset not found at {csv_path}. Please run generate_data.py first.")
