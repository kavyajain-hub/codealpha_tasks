import os
import sys
import pickle
import pandas as pd

# Add src to python path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from src.data_loader import load_and_preprocess_cancer_data
from src.train_models import train_all_models
from src.evaluate import evaluate_models, plot_comparison

def save_model(model, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'wb') as f:
        pickle.dump(model, f)

def run_pipeline():
    base_dir = os.path.dirname(__file__)
    models_dir = os.path.join(base_dir, "models")
    plots_dir = os.path.join(base_dir, "plots")
    
    # 1. Load Data
    print("\n--- Step 1: Loading UCI Breast Cancer Dataset ---")
    X_train, X_test, y_train, y_test, features, targets, scaler = load_and_preprocess_cancer_data()
    print(f"Data loading complete. Training set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    
    # 2. Train Models
    print("\n--- Step 2: Training Classifiers (SVM, LogReg, RandomForest, XGBoost) ---")
    models, train_times = train_all_models(X_train, y_train)
    
    # Save models and scaler
    for name, model in models.items():
        filename = name.lower().replace(" ", "_") + ".pkl"
        save_model(model, os.path.join(models_dir, filename))
    save_model(scaler, os.path.join(models_dir, "scaler.pkl"))
    print(f"All models successfully saved under: {models_dir}")
    
    # 3. Evaluate Models
    print("\n--- Step 3: Evaluating Classifiers ---")
    df_results = evaluate_models(models, X_test, y_test, train_times)
    
    # Print results
    pd.set_option('display.precision', 4)
    print("\nModel Evaluation Comparison Table:")
    print(df_results)
    
    # 4. Plot Comparison
    print("\n--- Step 4: Generating performance comparison plots ---")
    plot_comparison(df_results, os.path.join(plots_dir, "model_comparison.png"))
    
    # 5. Recommendation
    best_model_name = df_results['Accuracy'].idxmax()
    best_acc = df_results.loc[best_model_name, 'Accuracy']
    print(f"\nRecommended Classifier based on Accuracy: {best_model_name} ({best_acc*100:.2f}%)")
    print("Task 4 pipeline finished successfully!")

if __name__ == "__main__":
    run_pipeline()
