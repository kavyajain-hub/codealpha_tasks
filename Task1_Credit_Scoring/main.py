import os
import sys

# Add src to python path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from data.generate_data import generate_credit_data
from src.preprocessing import load_and_preprocess_data
from src.train import train_models, save_model
from src.evaluate import evaluate_model, plot_evaluation_curves, plot_feature_importance

def run_pipeline():
    base_dir = os.path.dirname(__file__)
    csv_path = os.path.join(base_dir, "data", "credit_data.csv")
    
    # 1. Generate data if not exists
    if not os.path.exists(csv_path):
        print("Dataset not found. Generating credit history data...")
        df = generate_credit_data(num_samples=5000)
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f"Data generated and saved to {csv_path}")
    else:
        print("Using existing credit history dataset.")
        
    # 2. Preprocess
    print("\n--- Preprocessing & Feature Engineering ---")
    X_train, X_test, y_train, y_test, scaler, features = load_and_preprocess_data(csv_path)
    print("Preprocessing completed successfully.")
    print(f"Features utilized: {features}")
    
    # 3. Train
    print("\n--- Model Training ---")
    lr_model, rf_model = train_models(X_train, y_train)
    
    # Save models
    models_dir = os.path.join(base_dir, "models")
    save_model(lr_model, os.path.join(models_dir, "logistic_regression.pkl"))
    save_model(rf_model, os.path.join(models_dir, "random_forest.pkl"))
    save_model(scaler, os.path.join(models_dir, "scaler.pkl"))
    
    # 4. Evaluate
    print("\n--- Model Evaluation ---")
    lr_metrics, lr_pred, lr_prob = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    rf_metrics, rf_pred, rf_prob = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    
    # Save curves and features importances
    plots_dir = os.path.join(base_dir, "plots")
    plot_evaluation_curves(y_test, lr_prob, rf_prob, os.path.join(plots_dir, "evaluation_curves.png"))
    plot_feature_importance(rf_model, features, os.path.join(plots_dir, "feature_importances.png"))
    
    # 5. Output Summary
    print("\n--- Pipeline Summary & Comparison ---")
    print(f"{'Metric':<18} | {'Logistic Regression':<20} | {'Random Forest':<15}")
    print("-" * 60)
    for metric in lr_metrics.keys():
        lr_val = lr_metrics[metric]
        rf_val = rf_metrics[metric]
        print(f"{metric:<18} | {lr_val:<20.4f} | {rf_val:<15.4f}")
    
    better_model = "Random Forest" if rf_metrics['ROC-AUC'] > lr_metrics['ROC-AUC'] else "Logistic Regression"
    print(f"\nRecommended Model based on ROC-AUC: {better_model}")
    print("Pipeline finished successfully!")

if __name__ == "__main__":
    run_pipeline()
