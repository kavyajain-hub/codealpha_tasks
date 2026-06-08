import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate_models(models, X_test, y_test, train_times):
    results = {}
    
    for name, model in models.items():
        # Predict labels
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'Train Time (s)': train_times[name]
        }
        
    # Convert results to DataFrame for easy manipulation & display
    df_results = pd.DataFrame(results).T
    return df_results

def plot_comparison(df_results, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # We want to plot Accuracy, Precision, Recall, and F1-Score
    plot_df = df_results[['Accuracy', 'Precision', 'Recall', 'F1-Score']].copy()
    
    # Melt dataframe for seaborn plotting
    plot_df = plot_df.reset_index().rename(columns={'index': 'Model'})
    plot_df_melted = pd.melt(plot_df, id_vars=['Model'], var_name='Metric', value_name='Value')
    
    plt.figure(figsize=(12, 7))
    sns.set_theme(style="whitegrid")
    
    # Draw a nested barplot to show metric scores for each model
    ax = sns.barplot(
        data=plot_df_melted, 
        x='Model', 
        y='Value', 
        hue='Metric', 
        palette='viridis',
        edgecolor='black',
        linewidth=1
    )
    
    # Customise chart
    plt.title('Disease Prediction Model Performance Comparison', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Classification Model', fontsize=12, labelpad=10)
    plt.ylabel('Score Value', fontsize=12, labelpad=10)
    plt.ylim(0.8, 1.02) # Standard zoom since cancer accuracy is high
    plt.legend(title='Metrics', loc='lower right', frameon=True, shadow=True)
    
    # Add values on top of bars
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{height:.3f}',
                        xy=(p.get_x() + p.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
            
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Model comparison bar chart saved to: {save_path}")
