# TabuLens: ML-Powered Tabular Insight Generator

TabuLens is a Python library that automates machine learning model training on tabular data and generates natural language explanations of model predictions using SHAP and LIME explainability techniques. It bridges the gap between complex ML analysis and human-readable insights.

## What TabuLens Does

TabuLens automates the complete machine learning workflow for tabular data analysis. Given a dataset and target column, it handles data preprocessing, trains multiple models, evaluates their performance, and generates natural language explanations of the results.

Example output:
> "Annual income is the strongest predictor of loan approval, contributing 34% to the prediction confidence. Employment years and credit score show moderate importance at 18% and 15% respectively."

## Key Features

- **Automated ML Pipeline**: Supports both classification and regression tasks
- **Multiple Model Types**: Random Forest, XGBoost, LightGBM, Logistic Regression, SVM
- **Dual Explainability**: SHAP and LIME integration for feature importance analysis
- **Natural Language Generation**: Converts ML explanations into readable insights
- **Model Comparison**: Automatic training and evaluation of multiple algorithms
- **Flexible Configuration**: Customizable preprocessing and training parameters

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/TabuLens.git
cd TabuLens

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from tabulens import TabularInsightGenerator

# Initialize TabuLens
generator = TabularInsightGenerator()

# Option 1: Load from file
results = generator.run_full_pipeline(
    data_path='your_dataset.csv',
    target_column='target_column_name'
)

# Option 2: Load from DataFrame
import pandas as pd
df = pd.read_csv('your_data.csv')
results = generator.run_full_pipeline(
    df=df,
    target_column='target_column_name'
)

# Get insights
print(results['insights_comprehensive'])
```

### Example with Built-in Datasets

```python
# Run with sample loan approval data
from examples.demo_classification import quick_demo
quick_demo()

# Run with sample house price data  
from examples.demo_regression import analyze_price_factors
analyze_price_factors()
```

## Detailed Usage

### Step-by-Step Analysis

```python
from tabulens import TabularInsightGenerator
import pandas as pd

# Initialize
generator = TabularInsightGenerator(verbose=True)

# Load data
df = pd.read_csv('your_dataset.csv')
generator.load_dataframe(df, target_column='your_target')

# Analyze data
analysis = generator.analyze_data()
print(f"Dataset shape: {analysis['shape']}")

# Preprocess data
generator.preprocess_data(
    handle_missing='impute',     # or 'drop'
    encode_categorical='label',  # or 'onehot'
    scale_features=True
)

# Train models
generator.train_models(
    model_names=['random_forest', 'xgboost', 'logistic_regression'],
    hyperparameter_tuning=False  # Set True for better performance
)

# Generate explanations
generator.generate_explanations(
    use_shap=True,
    use_lime=True,
    num_lime_instances=10
)

# Get insights
comprehensive_insights = generator.generate_insights('comprehensive')
quick_insights = generator.generate_insights('quick')

print("Comprehensive Analysis:")
print(comprehensive_insights)
print("\nQuick Summary:")
print(quick_insights)
```

### Advanced Configuration

```python
# Custom preprocessing and model training
results = generator.run_full_pipeline(
    data_path='dataset.csv',
    target_column='target',
    preprocess_params={
        'handle_missing': 'impute',
        'encode_categorical': 'onehot',
        'scale_features': True,
        'test_size': 0.2
    },
    model_params={
        'model_names': ['random_forest', 'xgboost', 'lightgbm'],
        'hyperparameter_tuning': True
    },
    explanation_params={
        'use_shap': True,
        'use_lime': True,
        'num_lime_instances': 20
    }
)
```

## Project Structure

```
TabuLens/
├── tabulens/                 # Main package
│   ├── __init__.py          # Package initialization
│   ├── core.py              # Main TabularInsightGenerator class
│   ├── data_processor.py    # Data loading and preprocessing
│   ├── model_trainer.py     # ML model training and evaluation
│   ├── explainer.py         # SHAP and LIME explainability
│   └── insight_generator.py # Natural language generation
├── examples/                # Demo scripts and datasets
│   ├── create_sample_data.py      # Generate sample datasets
│   ├── demo_classification.py     # Classification demo
│   ├── demo_regression.py         # Regression demo
│   ├── demo_notebook.py           # Jupyter notebook generator
│   ├── TabuLens_Demo.ipynb       # Interactive demo notebook
│   ├── loan_approval_data.csv     # Sample classification data
│   ├── house_price_data.csv       # Sample regression data
│   └── customer_churn_data.csv    # Sample churn data
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Try the Examples

### 1. Classification Demo
```bash
cd examples
python demo_classification.py --quick
```

### 2. Regression Demo
```bash
python demo_regression.py --factors
```

### 3. Interactive Jupyter Notebook
```bash
jupyter notebook TabuLens_Demo.ipynb
```

## Sample Outputs

### Classification Example (Loan Approval)
```
**Model Analysis Summary:**

Annual income is the strongest predictor of loan approval, contributing 34.2% to the prediction confidence.

Additionally, employment years and credit score also show significant influence on loan approval classification, with contributions of 18.4% and 15.7% respectively.

The model shows high confidence in its loan approval predictions.

Finally, to improve loan approval outcomes, focus on annual income optimization.

**Key Takeaway:** These insights provide a comprehensive understanding of the factors driving loan approval predictions in your dataset.
```

### Regression Example (House Prices)
```
**Model Analysis Summary:**

Square footage living is the primary driver of house price, accounting for 28.6% of the prediction variance.

Additionally, neighborhood type and school rating are secondary factors affecting house price, contributing 16.2% and 12.8% to the prediction.

The model explains 87.3% of the variance in house price.

**Key Takeaway:** These insights provide a comprehensive understanding of the factors driving house price predictions in your dataset.
```

## Supported Models

- **Classification**: Random Forest, XGBoost, LightGBM, Logistic Regression, SVM
- **Regression**: Random Forest, XGBoost, LightGBM, Linear Regression, SVR

## Supported Explainability Methods

- **SHAP**: TreeExplainer for tree-based models, KernelExplainer for others
- **LIME**: Tabular explainer for local interpretability
- **Comparison**: Automatic comparison between SHAP and LIME results

## Use Cases

- **Business Analytics**: Understand customer behavior drivers
- **Risk Assessment**: Identify key factors in loan/insurance decisions
- **Marketing**: Analyze factors affecting customer conversion
- **Operations**: Optimize processes based on key performance drivers
- **Research**: Generate insights from experimental data
- **Education**: Learn ML concepts through natural language explanations

## Contributing

Contributions are welcome! Areas for improvement:
- Additional model types
- More explainability methods
- Enhanced natural language generation
- Visualization capabilities
- Performance optimizations
