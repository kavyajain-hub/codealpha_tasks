import os
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def train_models(X_train, y_train, random_seed=42):
    print("Training Logistic Regression model...")
    lr_model = LogisticRegression(random_state=random_seed, max_iter=1000)
    lr_model.fit(X_train, y_train)
    
    print("Training Random Forest model...")
    rf_model = RandomForestClassifier(
        n_estimators=100, 
        max_depth=10, 
        random_state=random_seed, 
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    
    return lr_model, rf_model

def save_model(model, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved model to: {file_path}")

if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from src.preprocessing import load_and_preprocess_data
    
    base_dir = os.path.dirname(os.path.dirname(__file__))
    csv_path = os.path.join(base_dir, "data", "credit_data.csv")
    
    if os.path.exists(csv_path):
        X_train, X_test, y_train, y_test, scaler, features = load_and_preprocess_data(csv_path)
        lr_model, rf_model = train_models(X_train, y_train)
        
        # Save models and scaler
        save_model(lr_model, os.path.join(base_dir, "models", "logistic_regression.pkl"))
        save_model(rf_model, os.path.join(base_dir, "models", "random_forest.pkl"))
        save_model(scaler, os.path.join(base_dir, "models", "scaler.pkl"))
    else:
        print(f"Dataset not found at {csv_path}. Please run generate_data.py first.")
