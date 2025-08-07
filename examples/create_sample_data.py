"""
Create sample datasets for demonstrating TabuLens functionality.
Generates both classification and regression datasets with realistic features.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.preprocessing import LabelEncoder
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)


def create_loan_approval_dataset(n_samples: int = 1000) -> pd.DataFrame:
    """
    Create a loan approval classification dataset.
    
    Args:
        n_samples: Number of samples to generate
        
    Returns:
        DataFrame with loan approval data
    """
    # Generate base features
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=7,
        n_redundant=2,
        n_clusters_per_class=1,
        random_state=42
    )
    
    # Create meaningful feature names and transform features
    data = pd.DataFrame()
    
    # Income (most important feature)
    data['annual_income'] = np.exp(X[:, 0] * 0.5 + 10) * 1000  # 20k to 200k range
    data['annual_income'] = np.round(data['annual_income'], -3).astype(int)
    
    # Credit score
    data['credit_score'] = np.clip(X[:, 1] * 50 + 650, 300, 850).astype(int)
    
    # Employment duration in years
    data['employment_years'] = np.clip(X[:, 2] * 5 + 5, 0, 30).round(1)
    
    # Age
    data['age'] = np.clip(X[:, 3] * 10 + 35, 18, 80).astype(int)
    
    # Debt-to-income ratio
    data['debt_to_income_ratio'] = np.clip(X[:, 4] * 0.2 + 0.3, 0, 1).round(3)
    
    # Loan amount
    data['loan_amount'] = np.exp(X[:, 5] * 0.3 + 9) * 1000  # 5k to 100k range
    data['loan_amount'] = np.round(data['loan_amount'], -3).astype(int)
    
    # Education level (categorical)
    education_levels = ['High School', 'Bachelor', 'Master', 'PhD']
    education_probs = np.clip(X[:, 6], -2, 2)
    education_indices = np.digitize(education_probs, [-1, 0, 1]) 
    data['education_level'] = [education_levels[min(i, 3)] for i in education_indices]
    
    # Property type (categorical)
    property_types = ['Rent', 'Own', 'Mortgage']
    property_probs = np.clip(X[:, 7], -2, 2)
    property_indices = np.digitize(property_probs, [-0.5, 0.5])
    data['property_type'] = [property_types[min(i, 2)] for i in property_indices]
    
    # Number of dependents
    data['dependents'] = np.clip(X[:, 8] + 2, 0, 6).astype(int)
    
    # Previous defaults (binary)
    data['previous_defaults'] = (X[:, 9] > 0).astype(int)
    
    # Target variable (loan approved)
    # Make it realistic based on features
    approval_score = (
        0.4 * (data['annual_income'] - data['annual_income'].min()) / (data['annual_income'].max() - data['annual_income'].min()) +
        0.3 * (data['credit_score'] - 300) / 550 +
        0.2 * (1 - data['debt_to_income_ratio']) +
        0.1 * (data['employment_years'] / data['employment_years'].max()) -
        0.2 * data['previous_defaults']
    )
    
    # Add some noise and convert to binary
    approval_score += np.random.normal(0, 0.1, len(approval_score))
    data['loan_approved'] = (approval_score > 0.5).astype(int)
    
    return data


def create_house_price_dataset(n_samples: int = 1000) -> pd.DataFrame:
    """
    Create a house price regression dataset.
    
    Args:
        n_samples: Number of samples to generate
        
    Returns:
        DataFrame with house price data
    """
    # Generate base features
    X, y = make_regression(
        n_samples=n_samples,
        n_features=12,
        n_informative=8,
        noise=0.1,
        random_state=42
    )
    
    data = pd.DataFrame()
    
    # Square footage (most important)
    data['sqft_living'] = np.clip(X[:, 0] * 500 + 2000, 500, 5000).astype(int)
    
    # Number of bedrooms
    data['bedrooms'] = np.clip(X[:, 1] * 2 + 3, 1, 6).astype(int)
    
    # Number of bathrooms
    data['bathrooms'] = np.clip(X[:, 2] * 1.5 + 2, 1, 4).round(1)
    
    # Age of house
    data['house_age'] = np.clip(-X[:, 3] * 10 + 20, 0, 100).astype(int)
    
    # Garage size
    data['garage_size'] = np.clip(X[:, 4] * 1.5 + 2, 0, 4).astype(int)
    
    # Lot size
    data['lot_size'] = np.clip(X[:, 5] * 5000 + 8000, 2000, 20000).astype(int)
    
    # Distance to city center (km)
    data['distance_to_center'] = np.clip(X[:, 6] * 15 + 25, 5, 50).round(1)
    
    # School rating
    data['school_rating'] = np.clip(X[:, 7] * 2 + 7, 1, 10).round(1)
    
    # Neighborhood type (categorical)
    neighborhoods = ['Urban', 'Suburban', 'Rural']
    neighborhood_probs = np.clip(X[:, 8], -2, 2)
    neighborhood_indices = np.digitize(neighborhood_probs, [-0.5, 0.5])
    data['neighborhood_type'] = [neighborhoods[min(i, 2)] for i in neighborhood_indices]
    
    # Property condition (categorical)
    conditions = ['Poor', 'Fair', 'Good', 'Excellent']
    condition_probs = np.clip(X[:, 9], -2, 2)
    condition_indices = np.digitize(condition_probs, [-1, 0, 1])
    data['property_condition'] = [conditions[min(i, 3)] for i in condition_indices]
    
    # Has pool (binary)
    data['has_pool'] = (X[:, 10] > 0).astype(int)
    
    # Crime rate (lower is better)
    data['crime_rate'] = np.clip(X[:, 11] * 5 + 10, 1, 20).round(1)
    
    # Target variable (house price)
    # Make it realistic based on features
    base_price = (
        data['sqft_living'] * 150 +  # $150 per sqft
        data['bedrooms'] * 10000 +   # $10k per bedroom
        data['bathrooms'] * 8000 +   # $8k per bathroom
        -data['house_age'] * 1000 +  # Depreciation
        data['garage_size'] * 5000 + # $5k per garage space
        data['lot_size'] * 2 +       # $2 per sqft lot
        -data['distance_to_center'] * 1000 +  # Location premium
        data['school_rating'] * 8000 +        # School premium
        data['has_pool'] * 15000 +            # Pool premium
        -data['crime_rate'] * 2000            # Crime penalty
    )
    
    # Add neighborhood premium
    neighborhood_premium = {
        'Urban': 20000,
        'Suburban': 10000, 
        'Rural': 0
    }
    data['house_price'] = base_price + data['neighborhood_type'].map(neighborhood_premium)
    
    # Add condition adjustment
    condition_multiplier = {
        'Poor': 0.8,
        'Fair': 0.9,
        'Good': 1.0,
        'Excellent': 1.2
    }
    data['house_price'] *= data['property_condition'].map(condition_multiplier)
    
    # Add some noise and round
    data['house_price'] += np.random.normal(0, 15000, len(data))
    data['house_price'] = np.clip(data['house_price'], 50000, 1000000).round(-3).astype(int)
    
    return data


def create_customer_churn_dataset(n_samples: int = 1000) -> pd.DataFrame:
    """
    Create a customer churn classification dataset.
    
    Args:
        n_samples: Number of samples to generate
        
    Returns:
        DataFrame with customer churn data
    """
    # Generate base features
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=7,
        n_redundant=2,
        n_clusters_per_class=1,
        class_sep=0.8,
        random_state=42
    )
    
    data = pd.DataFrame()
    
    # Customer tenure (months)
    data['tenure_months'] = np.clip(X[:, 0] * 12 + 24, 1, 72).astype(int)
    
    # Monthly charges
    data['monthly_charges'] = np.clip(X[:, 1] * 30 + 60, 20, 150).round(2)
    
    # Total charges
    data['total_charges'] = data['tenure_months'] * data['monthly_charges'] + np.random.normal(0, 100, len(data))
    data['total_charges'] = np.clip(data['total_charges'], 20, 10000).round(2)
    
    # Number of support tickets
    data['support_tickets'] = np.clip(X[:, 2] * 3 + 2, 0, 15).astype(int)
    
    # Contract type (categorical)
    contracts = ['Month-to-month', 'One year', 'Two year']
    contract_probs = np.clip(X[:, 3], -2, 2)
    contract_indices = np.digitize(contract_probs, [-0.5, 0.5])
    data['contract_type'] = [contracts[min(i, 2)] for i in contract_indices]
    
    # Payment method (categorical)
    payment_methods = ['Credit card', 'Bank transfer', 'Electronic check', 'Mailed check']
    payment_probs = np.clip(X[:, 4], -2, 2)
    payment_indices = np.digitize(payment_probs, [-1, 0, 1])
    data['payment_method'] = [payment_methods[min(i, 3)] for i in payment_indices]
    
    # Internet service type
    internet_types = ['DSL', 'Fiber optic', 'No internet']
    internet_probs = np.clip(X[:, 5], -2, 2)
    internet_indices = np.digitize(internet_probs, [-0.5, 0.5])
    data['internet_service'] = [internet_types[min(i, 2)] for i in internet_indices]
    
    # Senior citizen (binary)
    data['senior_citizen'] = (X[:, 6] > 0).astype(int)
    
    # Has dependents (binary)
    data['has_dependents'] = (X[:, 7] > 0).astype(int)
    
    # Paperless billing (binary)
    data['paperless_billing'] = (X[:, 8] > 0).astype(int)
    
    # Usage intensity (GB per month)
    data['avg_monthly_gb'] = np.clip(X[:, 9] * 100 + 150, 10, 500).round(1)
    
    # Target variable (customer churned)
    # Make it realistic based on features
    churn_score = (
        -0.3 * (data['tenure_months'] / data['tenure_months'].max()) +  # Longer tenure = less churn
        0.2 * (data['monthly_charges'] / data['monthly_charges'].max()) +  # Higher charges = more churn
        0.4 * (data['support_tickets'] / data['support_tickets'].max()) +  # More tickets = more churn
        0.1 * data['senior_citizen'] +  # Seniors churn more
        -0.2 * data['has_dependents']   # People with dependents churn less
    )
    
    # Contract type effect
    contract_effect = {
        'Month-to-month': 0.3,
        'One year': 0.0,
        'Two year': -0.3
    }
    churn_score += data['contract_type'].map(contract_effect)
    
    # Add noise and convert to binary
    churn_score += np.random.normal(0, 0.1, len(churn_score))
    data['churned'] = (churn_score > 0.2).astype(int)
    
    return data


def main():
    """
    Generate all sample datasets and save them.
    """
    print("Creating sample datasets for TabuLens...")
    
    # Create datasets
    loan_data = create_loan_approval_dataset(1000)
    house_data = create_house_price_dataset(1000)
    churn_data = create_customer_churn_dataset(1000)
    
    # Save datasets
    loan_data.to_csv('../examples/loan_approval_data.csv', index=False)
    house_data.to_csv('../examples/house_price_data.csv', index=False)
    churn_data.to_csv('../examples/customer_churn_data.csv', index=False)
    
    print("Sample datasets created:")
    print(f"1. Loan Approval Dataset: {loan_data.shape} - Classification")
    print(f"   Target: loan_approved")
    print(f"   Example insight: 'Annual income is the strongest predictor of loan approval'")
    print()
    
    print(f"2. House Price Dataset: {house_data.shape} - Regression")
    print(f"   Target: house_price")
    print(f"   Example insight: 'Square footage is the primary driver of house price'")
    print()
    
    print(f"3. Customer Churn Dataset: {churn_data.shape} - Classification")
    print(f"   Target: churned")
    print(f"   Example insight: 'Support tickets are the biggest predictor of customer churn'")
    print()
    
    print("Datasets saved to examples/ directory")
    
    # Display sample data
    print("\\nSample from Loan Approval Dataset:")
    print(loan_data.head())
    print("\\nTarget distribution:")
    print(loan_data['loan_approved'].value_counts())


if __name__ == "__main__":
    main()