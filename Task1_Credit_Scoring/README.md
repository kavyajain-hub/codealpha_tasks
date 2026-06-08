# Task 1: Credit Scoring Model

This project implements a Credit Scoring Model designed to predict an individual's creditworthiness (Good/Bad credit risk) based on their financial history and profiles.

## Project Structure

```text
Task1_Credit_Scoring/
├── data/
│   ├── generate_data.py          # Script to generate synthetic credit data
│   └── credit_data.csv           # Generated credit dataset (5000 rows)
├── models/
│   ├── logistic_regression.pkl   # Saved Logistic Regression model
│   ├── random_forest.pkl         # Saved Random Forest model
│   └── scaler.pkl                # Standard scaler for inference scaling
├── plots/
│   ├── evaluation_curves.png     # ROC and Precision-Recall comparison plots
│   └── feature_importances.png   # Feature importances for Random Forest
├── src/
│   ├── preprocessing.py          # Feature engineering and scaling functions
│   ├── train.py                  # Model training and saving script
│   └── evaluate.py               # Model evaluation and curve plotting script
├── main.py                       # Orchestrator to run the entire pipeline
└── README.md                     # This documentation file
```

## Features Used

The following features were used to build the model:
1. **Age**: Individual's age.
2. **Annual_Income**: Total yearly earnings.
3. **Total_Debt**: Total outstanding liabilities.
4. **Credit_Card_Utilization**: Ratio of card balance to total limit.
5. **Payment_Delay_Days**: Total days payments have been overdue.
6. **Open_Credit_Lines**: Number of open accounts.
7. **Prior_Defaults**: Number of defaults in the past (binary: 0 or 1).

### Engineered Features
1. **Debt_to_Income_Ratio** (`Total_Debt / Annual_Income`): Standard debt capacity metric.
2. **Risk_Score**: Combined metric measuring general default tendencies.
3. **Accounts_Per_Year_Of_Age**: Open accounts normalised by active credit history years.

## Models and Algorithms

Two classification models were trained and evaluated:
1. **Logistic Regression**: A robust linear classifier that computes feature coefficients.
2. **Random Forest Classifier**: A non-linear ensemble model using 100 decision trees to capture feature interactions.

## Evaluation Metrics

The pipeline outputs:
- **Accuracy**: General model correctness.
- **Precision**: Fraction of predicted good credit borrowers that are actually good.
- **Recall**: Fraction of actual good credit borrowers correctly identified.
- **F1-Score**: Harmonic mean of Precision and Recall.
- **ROC-AUC**: Model's ability to distinguish between creditworthy and risky individuals.

Evaluation curves (ROC Curve & Precision-Recall Curve) are generated and saved under `plots/evaluation_curves.png`.

## Execution

To run the pipeline end-to-end, execute:
```bash
python main.py
```
This will automatically generate the dataset, train both models, print evaluation summaries, and generate metric charts.
