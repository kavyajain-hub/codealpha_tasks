# Task 4: Disease Prediction from Medical Data

This project applies machine learning classification algorithms to predict the presence of breast cancer (malignant vs. benign) using structured patient measurements from the UCI Breast Cancer Wisconsin (Diagnostic) Dataset.

## Project Structure

```text
Task4_Disease_Prediction/
├── models/
│   ├── svm.pkl                   # Saved Support Vector Classifier model
│   ├── logistic_regression.pkl   # Saved Logistic Regression model
│   ├── random_forest.pkl         # Saved Random Forest Classifier model
│   ├── xgboost.pkl               # Saved XGBoost Classifier model
│   └── scaler.pkl                # Standard Scaler for feature normalization
├── plots/
│   └── model_comparison.png      # Bar chart comparing the performance metrics of all 4 models
├── src/
│   ├── data_loader.py            # Dataset loader and standard scaler preprocessing script
│   ├── train_models.py           # Script to train all 4 classifiers and track training time
│   └── evaluate.py               # Evaluation metric scorer and bar chart plotting script
├── main.py                       # Orchestrator to run the entire pipeline
└── README.md                     # This documentation file
```

## Dataset Specifications

- **Dataset**: UCI Breast Cancer Wisconsin (Diagnostic) Dataset.
- **Attributes**: 30 continuous features computed from digitized images of fine needle aspirates (FNA) of breast masses (e.g., cell nucleus radius, texture, perimeter, area, smoothness, compactness, concavity, symmetry, fractal dimension).
- **Target**: Binary classification (Malignant vs. Benign).
- **Split**: 80% Training, 20% Testing (stratified split to maintain class ratios).
- **Preprocessing**: Feature standardisation (`StandardScaler`) is applied to ensure that distance-based metrics (such as SVM or Logistic Regression) are not dominated by features with larger scales.

## Models Evaluated

1. **Support Vector Machine (SVM)**: Uses a Radial Basis Function (RBF) kernel to create a non-linear decision boundary in high-dimensional space.
2. **Logistic Regression**: Linear model with L2 regularization that estimates disease probability.
3. **Random Forest Classifier**: Ensemble of 100 decision trees to capture feature splits.
4. **XGBoost Classifier**: Gradient-boosted decision trees designed for high efficiency and predictive power.

## Performance Metrics & Results

All models were evaluated using the following metrics:
- **Accuracy**: Proportion of overall correct classifications.
- **Precision**: Proportion of predicted positive cases that are correct.
- **Recall (Sensitivity)**: Proportion of actual positive cases correctly identified.
- **F1-Score**: Harmonic mean of Precision and Recall.
- **Training Time**: Duration (in seconds) to train the model.

### Metric Results

| Model | Accuracy | Precision | Recall | F1-Score | Train Time (s) |
|---|---|---|---|---|---|
| **SVM** | **98.25%** | 98.61% | 98.61% | 98.61% | 0.0275s |
| **Logistic Regression** | **98.25%** | 98.61% | 98.61% | 98.61% | 0.0120s |
| **Random Forest** | 95.61% | 95.89% | 97.22% | 96.55% | 0.3612s |
| **XGBoost** | 94.74% | 94.59% | 97.22% | 95.89% | 0.2425s |

A visual bar chart comparing these models across metrics is saved in `plots/model_comparison.png`.

## Execution

To run the pipeline end-to-end, execute:
```bash
python main.py
```
This will load the dataset, train and time all models, export their pickle weights to `models/`, output the metrics table in the console, and generate the comparative performance plot.
