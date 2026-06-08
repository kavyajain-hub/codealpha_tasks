import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_cancer_data(test_size=0.2, random_seed=42):
    # Load UCI Breast Cancer dataset from scikit-learn
    cancer_data = load_breast_cancer()
    
    X = cancer_data.data
    y = cancer_data.target
    feature_names = cancer_data.feature_names
    target_names = cancer_data.target_names  # ['malignant', 'benign']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed, stratify=y
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names, target_names, scaler

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, features, targets, scaler = load_and_preprocess_cancer_data()
    print("Breast Cancer Dataset loaded and preprocessed successfully!")
    print(f"Number of features: {len(features)}")
    print(f"Features: {list(features[:5])} ...")
    print(f"Target classes: {list(targets)}")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print("Class ratio in train:", np.bincount(y_train) / len(y_train))
