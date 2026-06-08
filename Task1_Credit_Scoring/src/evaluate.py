import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, classification_report, roc_curve, precision_recall_curve
)

def evaluate_model(model, X_test, y_test, model_name="Model"):
    # Hard predictions
    y_pred = model.predict(X_test)
    
    # Probability predictions (for ROC/PR curves and ROC-AUC)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    roc_auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None
    
    metrics = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc
    }
    
    print(f"\n==================== {model_name} Evaluation ====================")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    if roc_auc is not None:
        print(f"ROC-AUC:   {roc_auc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Bad Credit (0)', 'Good Credit (1)']))
    
    return metrics, y_pred, y_prob

def plot_evaluation_curves(y_test, lr_prob, rf_prob, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. ROC Curve
    if lr_prob is not None:
        lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_prob)
        lr_auc = roc_auc_score(y_test, lr_prob)
        ax1.plot(lr_fpr, lr_tpr, label=f'Logistic Regression (AUC = {lr_auc:.3f})', color='#3498db', lw=2)
        
    if rf_prob is not None:
        rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)
        rf_auc = roc_auc_score(y_test, rf_prob)
        ax1.plot(rf_fpr, rf_tpr, label=f'Random Forest (AUC = {rf_auc:.3f})', color='#2ecc71', lw=2)
        
    ax1.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('Receiver Operating Characteristic (ROC) Curve')
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # 2. Precision-Recall Curve
    if lr_prob is not None:
        lr_precision, lr_recall, _ = precision_recall_curve(y_test, lr_prob)
        ax2.plot(lr_recall, lr_precision, label='Logistic Regression', color='#3498db', lw=2)
        
    if rf_prob is not None:
        rf_precision, rf_recall, _ = precision_recall_curve(y_test, rf_prob)
        ax2.plot(rf_recall, rf_precision, label='Random Forest', color='#2ecc71', lw=2)
        
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curve')
    ax2.legend(loc='lower left')
    ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"\nEvaluation curves saved to: {save_path}")

def plot_feature_importance(model, feature_names, save_path):
    if not hasattr(model, 'feature_importances_'):
        return
        
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title("Random Forest - Feature Importances")
    plt.bar(range(len(importances)), importances[indices], color='#2ecc71', align="center")
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.xlim([-1, len(importances)])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Feature importance plot saved to: {save_path}")

if __name__ == "__main__":
    # Test evaluation module
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from src.preprocessing import load_and_preprocess_data
    
    base_dir = os.path.dirname(os.path.dirname(__file__))
    csv_path = os.path.join(base_dir, "data", "credit_data.csv")
    
    lr_path = os.path.join(base_dir, "models", "logistic_regression.pkl")
    rf_path = os.path.join(base_dir, "models", "random_forest.pkl")
    
    if os.path.exists(csv_path) and os.path.exists(lr_path) and os.path.exists(rf_path):
        X_train, X_test, y_train, y_test, scaler, features = load_and_preprocess_data(csv_path)
        
        with open(lr_path, 'rb') as f:
            lr_model = pickle.load(f)
        with open(rf_path, 'rb') as f:
            rf_model = pickle.load(f)
            
        lr_metrics, lr_pred, lr_prob = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
        rf_metrics, rf_pred, rf_prob = evaluate_model(rf_model, X_test, y_test, "Random Forest")
        
        plot_evaluation_curves(
            y_test, lr_prob, rf_prob, 
            os.path.join(base_dir, "plots", "evaluation_curves.png")
        )
        
        plot_feature_importance(
            rf_model, features,
            os.path.join(base_dir, "plots", "feature_importances.png")
        )
    else:
        print("Missing dataset or model files. Run generate_data.py and train.py first.")
