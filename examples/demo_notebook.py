"""
Create a Jupyter notebook demonstrating TabuLens capabilities.
This script generates a comprehensive notebook with examples.
"""

import nbformat as nbf
import os

def create_demo_notebook():
    """
    Create a comprehensive Jupyter notebook demonstrating TabuLens.
    """
    nb = nbf.v4.new_notebook()
    
    # Add cells to the notebook
    cells = []
    
    # Title cell
    cells.append(nbf.v4.new_markdown_cell("""
# TabuLens: ML-Powered Tabular Insight Generator
## Comprehensive Demo Notebook

This notebook demonstrates the complete TabuLens pipeline for generating natural language insights from tabular data using machine learning and explainability techniques.

### What TabuLens Does:
1. **Automated ML Pipeline**: Train multiple models on your tabular data
2. **Model Explainability**: Use SHAP and LIME for feature importance analysis
3. **Natural Language Insights**: Convert complex ML explanations into human-readable insights

### Examples in this notebook:
- Classification: Loan Approval Prediction
- Regression: House Price Prediction
- Custom Dataset Analysis
"""))
    
    # Setup and imports
    cells.append(nbf.v4.new_code_cell("""
# Install required packages (run if needed)
# !pip install pandas numpy scikit-learn shap lime matplotlib seaborn xgboost lightgbm plotly

import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Add TabuLens to path
sys.path.append('..')

# Import TabuLens
from tabulens import TabularInsightGenerator
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("TabuLens imported successfully!")
"""))
    
    # Create sample data
    cells.append(nbf.v4.new_markdown_cell("""
## 1. Creating Sample Datasets

First, let's create some realistic sample datasets to demonstrate TabuLens capabilities.
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# Create sample datasets
from create_sample_data import create_loan_approval_dataset, create_house_price_dataset, create_customer_churn_dataset

# Generate datasets
loan_data = create_loan_approval_dataset(1000)
house_data = create_house_price_dataset(1000)
churn_data = create_customer_churn_dataset(1000)

print("Sample datasets created:")
print(f"1. Loan Approval: {loan_data.shape}")
print(f"2. House Prices: {house_data.shape}")
print(f"3. Customer Churn: {churn_data.shape}")
"""))
    
    # Classification demo
    cells.append(nbf.v4.new_markdown_cell("""
## 2. Classification Demo: Loan Approval Prediction

Let's predict loan approvals and understand what factors drive the decisions.
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# Initialize TabuLens for classification
loan_generator = TabularInsightGenerator(verbose=True)

# Load the loan approval dataset
loan_generator.load_dataframe(loan_data, target_column='loan_approved')

# Analyze the data
analysis = loan_generator.analyze_data()
print("Data Analysis:")
print(f"Shape: {analysis['shape']}")
print(f"Target distribution: {analysis['target_distribution']}")
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# Run the complete pipeline for loan approval
loan_results = loan_generator.run_full_pipeline(
    df=loan_data,
    target_column='loan_approved',
    preprocess_params={
        'encode_categorical': 'label',
        'scale_features': True
    },
    model_params={
        'model_names': ['random_forest', 'xgboost', 'logistic_regression']
    },
    explanation_params={
        'use_shap': True,
        'use_lime': True,
        'num_lime_instances': 10
    }
)
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# Display loan approval insights
print("=== LOAN APPROVAL INSIGHTS ===")
print(loan_results['insights_comprehensive'])
print("\\n=== QUICK INSIGHTS ===")
print(loan_results['insights_quick'])
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# Show model comparison for loan approval
model_comparison = loan_generator.get_model_comparison()
print("Model Performance Comparison:")
print(model_comparison)

# Plot model comparison
plt.figure(figsize=(10, 6))
model_comparison['accuracy'].plot(kind='bar')
plt.title('Model Accuracy Comparison - Loan Approval')
plt.ylabel('Accuracy')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# Feature importance analysis for loan approval
shap_importance = loan_generator.get_feature_importance('shap')

# Plot feature importance
plt.figure(figsize=(12, 8))
features = list(shap_importance.keys())[:10]
importance = list(shap_importance.values())[:10]

plt.barh(range(len(features)), importance)
plt.yticks(range(len(features)), features)
plt.xlabel('SHAP Importance')
plt.title('Top 10 Features for Loan Approval (SHAP)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

print("\\nTop 5 loan approval factors:")
for i, (feature, imp) in enumerate(list(shap_importance.items())[:5]):
    print(f"{i+1}. {feature}: {imp:.4f}")
"""))
    
    # Regression demo
    cells.append(nbf.v4.new_markdown_cell("""
## 3. Regression Demo: House Price Prediction

Now let's predict house prices and understand what drives property values.
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# Initialize TabuLens for regression
house_generator = TabularInsightGenerator(verbose=True)

# Run the complete pipeline for house prices
house_results = house_generator.run_full_pipeline(
    df=house_data,
    target_column='house_price',
    preprocess_params={
        'encode_categorical': 'label',
        'scale_features': True
    },
    model_params={
        'model_names': ['random_forest', 'xgboost', 'linear_regression']
    },
    explanation_params={
        'use_shap': True,
        'use_lime': True
    }
)
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# Display house price insights
print("=== HOUSE PRICE INSIGHTS ===")
print(house_results['insights_comprehensive'])
print("\\n=== QUICK INSIGHTS ===")
print(house_results['insights_quick'])
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# House price model comparison
house_model_comparison = house_generator.get_model_comparison()
print("House Price Model Performance:")
print(house_model_comparison)

# Plot R² scores
plt.figure(figsize=(10, 6))
house_model_comparison['r2_score'].plot(kind='bar')
plt.title('Model R² Score Comparison - House Prices')
plt.ylabel('R² Score')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# House price feature importance
house_shap_importance = house_generator.get_feature_importance('shap')

# Plot feature importance
plt.figure(figsize=(12, 8))
features = list(house_shap_importance.keys())[:10]
importance = list(house_shap_importance.values())[:10]

plt.barh(range(len(features)), importance)
plt.yticks(range(len(features)), features)
plt.xlabel('SHAP Importance')
plt.title('Top 10 Features for House Price (SHAP)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

print("\\nTop 5 house price drivers:")
for i, (feature, imp) in enumerate(list(house_shap_importance.items())[:5]):
    print(f"{i+1}. {feature}: {imp:.4f}")
"""))
    
    # Predictions visualization
    cells.append(nbf.v4.new_code_cell("""
# Visualize house price predictions
best_model = house_generator.model_trainer.best_model
X_test = house_generator.processed_data['X_test']
y_test = house_generator.processed_data['y_test']
predictions = best_model.predict(X_test)

plt.figure(figsize=(10, 8))
plt.scatter(y_test, predictions, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('House Price Predictions vs Actual')
plt.tight_layout()
plt.show()

# Calculate and display metrics
from sklearn.metrics import mean_absolute_error, r2_score
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print(f"Mean Absolute Error: ${mae:,.0f}")
print(f"R² Score: {r2:.3f}")
"""))
    
    # Custom analysis
    cells.append(nbf.v4.new_markdown_cell("""
## 4. Custom Analysis: Your Own Dataset

Here's how to use TabuLens with your own dataset:
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# Example: Analyzing your own data
# Uncomment and modify the following code:

# # Load your data
# your_data = pd.read_csv('your_dataset.csv')
# 
# # Initialize TabuLens
# your_generator = TabularInsightGenerator()
# 
# # Run analysis
# your_results = your_generator.run_full_pipeline(
#     df=your_data,
#     target_column='your_target_column',  # Replace with your target
#     preprocess_params={
#         'handle_missing': 'impute',      # or 'drop'
#         'encode_categorical': 'label',   # or 'onehot'
#         'scale_features': True
#     }
# )
# 
# # Get insights
# print(your_results['insights_comprehensive'])

print("Template code provided above for your own dataset analysis!")
"""))
    
    # Comparison of methods
    cells.append(nbf.v4.new_markdown_cell("""
## 5. Comparing SHAP vs LIME Explanations

Let's compare how different explainability methods rank feature importance.
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# Compare SHAP and LIME importance for loan approval
if 'comparison' in loan_results:
    print("=== SHAP vs LIME COMPARISON ===")
    print(loan_results['insights_comparison'])
    
    # Get comparison data
    comparison_df = loan_generator.explanations['comparison']['comparison_df']
    correlation = loan_generator.explanations['comparison']['correlation']
    
    # Plot comparison
    plt.figure(figsize=(12, 5))
    
    # Scatter plot
    plt.subplot(1, 2, 1)
    plt.scatter(comparison_df['SHAP_Importance'], comparison_df['LIME_Importance'], alpha=0.7)
    plt.xlabel('SHAP Importance')
    plt.ylabel('LIME Importance')
    plt.title(f'SHAP vs LIME\\n(Correlation: {correlation:.3f})')
    
    # Top features comparison
    plt.subplot(1, 2, 2)
    top_10 = comparison_df.head(10)
    x = range(len(top_10))
    width = 0.35
    
    plt.bar([i - width/2 for i in x], top_10['SHAP_Importance'], width, label='SHAP', alpha=0.7)
    plt.bar([i + width/2 for i in x], top_10['LIME_Importance'], width, label='LIME', alpha=0.7)
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.title('Top 10 Features Comparison')
    plt.xticks(x, top_10.index, rotation=45)
    plt.legend()
    
    plt.tight_layout()
    plt.show()
else:
    print("Comparison data not available. Ensure both SHAP and LIME are enabled.")
"""))
    
    # Summary and conclusions
    cells.append(nbf.v4.new_markdown_cell("""
## 6. Summary and Key Takeaways

### What We Accomplished:
1. **Classification Analysis**: Identified key factors for loan approval decisions
2. **Regression Analysis**: Determined primary drivers of house prices
3. **Model Comparison**: Evaluated multiple ML algorithms automatically
4. **Explainability**: Used both SHAP and LIME for comprehensive feature analysis
5. **Natural Language Insights**: Generated human-readable explanations

### Key Benefits of TabuLens:
- **Automated Pipeline**: Complete ML workflow in a few lines of code
- **Multiple Models**: Automatic training and comparison of various algorithms
- **Dual Explainability**: Both SHAP and LIME explanations for robust insights
- **Natural Language**: Complex ML insights converted to plain English
- **Flexibility**: Works with any tabular dataset (classification or regression)

### Next Steps:
1. Try TabuLens with your own datasets
2. Experiment with different preprocessing options
3. Use hyperparameter tuning for better model performance
4. Export results for reporting and presentation

### Example Insights Generated:
- "Annual income is the strongest predictor of loan approval, contributing 34% to the prediction confidence"
- "Square footage is the primary driver of house price, accounting for 28% of the prediction variance"
"""))
    
    cells.append(nbf.v4.new_code_cell("""
# Final demonstration: Quick one-liner analysis
print("=== QUICK ONE-LINER ANALYSIS ===")
print("This is how easy TabuLens makes ML analysis:")
print()

# One-liner for any dataset
quick_generator = TabularInsightGenerator(verbose=False)
quick_results = quick_generator.run_full_pipeline(
    df=churn_data, 
    target_column='churned'
)

print("Customer Churn Insights (generated in one command):")
print(quick_results['insights_quick'])
"""))
    
    # Add all cells to notebook
    nb.cells = cells
    
    # Write notebook
    notebook_path = 'TabuLens_Demo.ipynb'
    with open(notebook_path, 'w') as f:
        nbf.write(nb, f)
    
    print(f"Demo notebook created: {notebook_path}")
    return notebook_path

if __name__ == "__main__":
    create_demo_notebook()