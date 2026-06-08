import os
import numpy as np
import pandas as pd

def generate_credit_data(num_samples=5000, random_seed=42):
    np.random.seed(random_seed)
    
    # 1. Generate features
    # Age: 18 to 80
    age = np.random.randint(18, 81, size=num_samples)
    
    # Annual Income: $15,000 to $200,000, log-normal-ish distribution
    annual_income = np.exp(np.random.normal(10.8, 0.5, size=num_samples)).astype(int)
    annual_income = np.clip(annual_income, 12000, 250000)
    
    # Total Debt: correlated with income
    debt_factor = np.random.beta(2, 5, size=num_samples) # mostly lower debt-to-income
    total_debt = (annual_income * debt_factor * np.random.uniform(0.5, 1.5, size=num_samples)).astype(int)
    
    # Credit Card Utilization Rate: 0.0 to 1.0, skewed towards lower utilization
    credit_utilization = np.random.beta(1.5, 3.5, size=num_samples)
    
    # Payment Delay Days: mostly 0, but some default/late behaviors
    # We can model this with an exponential-like distribution, then zero out most of it
    delay_prob = np.random.uniform(0, 1, size=num_samples)
    payment_delay_days = np.zeros(num_samples, dtype=int)
    late_mask = delay_prob > 0.75
    payment_delay_days[late_mask] = np.random.exponential(scale=15, size=np.sum(late_mask)).astype(int)
    payment_delay_days = np.clip(payment_delay_days, 0, 120)
    
    # Number of Open Credit Lines: 1 to 20
    open_credit_lines = np.random.randint(1, 21, size=num_samples)
    
    # Prior Defaults: 0 or 1, higher probability for people with long delays or high utilization
    default_prob = 0.02 + 0.15 * (payment_delay_days > 30) + 0.1 * (credit_utilization > 0.8)
    prior_defaults = np.random.binomial(1, np.clip(default_prob, 0, 1))
    
    # 2. Construct a scoring model to determine creditworthiness
    # Calculate Debt to Income Ratio
    debt_to_income = total_debt / annual_income
    
    # Score formula: base value + coefficients
    # A positive score means higher creditworthiness (1 = Good, 0 = Bad)
    score = (
        1.5 
        - 2.0 * debt_to_income
        - 1.5 * credit_utilization
        - 0.03 * payment_delay_days
        - 2.5 * prior_defaults
        + 0.01 * (age - 40)
        + 0.05 * open_credit_lines
        + np.random.normal(0, 0.75, size=num_samples) # add noise
    )
    
    # Convert to probability using sigmoid
    prob = 1 / (1 + np.exp(-score))
    
    # Target variable: 1 for Good credit (creditworthy), 0 for Bad (high risk)
    creditworthiness = np.random.binomial(1, prob)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Age': age,
        'Annual_Income': annual_income,
        'Total_Debt': total_debt,
        'Credit_Card_Utilization': credit_utilization,
        'Payment_Delay_Days': payment_delay_days,
        'Open_Credit_Lines': open_credit_lines,
        'Prior_Defaults': prior_defaults,
        'Creditworthiness': creditworthiness
    })
    
    return df

if __name__ == "__main__":
    print("Generating synthetic credit dataset...")
    df = generate_credit_data()
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(__file__), exist_ok=True)
    
    # Save to CSV
    csv_path = os.path.join(os.path.dirname(__file__), "credit_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"Dataset saved to: {csv_path}")
    print(f"Dataset shape: {df.shape}")
    print("\nClass distribution:")
    print(df['Creditworthiness'].value_counts(normalize=True))
    print("\nFirst 5 rows:")
    print(df.head())
