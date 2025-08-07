"""
Demonstration script for TabuLens regression capabilities.
Uses the house price dataset to showcase the complete pipeline.
"""

import sys
import os

# Add parent directory to path to import tabulens
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tabulens import TabularInsightGenerator
import pandas as pd
import numpy as np

def main():
    """
    Demonstrate TabuLens regression capabilities.
    """
    print("=" * 60)
    print("TABULENS REGRESSION DEMO")
    print("Dataset: House Price Prediction")
    print("=" * 60)
    
    # Initialize TabuLens
    generator = TabularInsightGenerator(verbose=True)
    
    # Check if sample data exists
    data_path = 'examples/house_price_data.csv'
    if not os.path.exists(data_path):
        print("Sample data not found. Creating it first...")
        from create_sample_data import create_house_price_dataset
        house_data = create_house_price_dataset(1000)
        house_data.to_csv(data_path, index=False)
        print(f"Sample data created: {data_path}")
    
    try:
        # Run the complete pipeline
        results = generator.run_full_pipeline(
            data_path=data_path,
            target_column='house_price',
            preprocess_params={
                'handle_missing': 'impute',
                'encode_categorical': 'label',
                'scale_features': True,
                'test_size': 0.2
            },
            model_params={
                'model_names': ['random_forest', 'xgboost', 'linear_regression'],
                'hyperparameter_tuning': False
            },
            explanation_params={
                'use_shap': True,
                'use_lime': True,
                'num_lime_instances': 10
            }
        )
        
        print("\\n" + "=" * 60)
        print("PIPELINE RESULTS")
        print("=" * 60)
        
        # Display model comparison
        print("\\nMODEL COMPARISON:")
        model_comparison = generator.get_model_comparison()
        print(model_comparison)
        
        # Display feature importance
        print("\\nFEATURE IMPORTANCE (SHAP):")
        shap_importance = generator.get_feature_importance('shap')
        for i, (feature, importance) in enumerate(list(shap_importance.items())[:10]):
            print(f"{i+1:2d}. {feature:25s}: {importance:.4f}")
        
        # Display quick insights
        print("\\n" + "=" * 60)
        print("QUICK INSIGHTS")
        print("=" * 60)
        print(results['insights_quick'])
        
        # Display comprehensive insights
        print("\\n" + "=" * 60)
        print("COMPREHENSIVE INSIGHTS")
        print("=" * 60)
        print(results['insights_comprehensive'])
        
        # Display comparison insights if available
        if 'insights_comparison' in results:
            print("\\n" + "=" * 60)
            print("EXPLANATION COMPARISON INSIGHTS")
            print("=" * 60)
            print(results['insights_comparison'])
        
        # Show prediction examples
        print("\\n" + "=" * 60)
        print("PREDICTION EXAMPLES")
        print("=" * 60)
        
        # Get some test predictions
        best_model = generator.model_trainer.best_model
        X_test = generator.processed_data['X_test'][:5]
        y_test = generator.processed_data['y_test'][:5]
        predictions = best_model.predict(X_test)
        
        print("Sample predictions vs actual prices:")
        for i in range(len(predictions)):
            print(f"Predicted: ${predictions[i]:,.0f} | Actual: ${y_test[i]:,.0f} | Error: ${abs(predictions[i] - y_test[i]):,.0f}")
        
        # Export results
        output_dir = 'examples/house_price_results'
        exported_files = generator.export_results(output_dir)
        
        print("\\n" + "=" * 60)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Best Model: {results['pipeline_summary']['best_model']}")
        print(f"Pipeline Duration: {results['pipeline_summary']['duration_seconds']:.2f} seconds")
        print(f"Results exported to: {output_dir}")
        
        # Display some key metrics
        best_model_metrics = results['training'][results['pipeline_summary']['best_model']]
        print(f"\\nBest Model Performance:")
        for metric, value in best_model_metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        print("\\nKey Insights Preview:")
        shap_top_3 = list(shap_importance.keys())[:3]
        print(f"  Top 3 Price Drivers: {', '.join(shap_top_3)}")
        
        return results
        
    except Exception as e:
        print(f"\\nError running demo: {str(e)}")
        print("Please ensure all dependencies are installed: pip install -r requirements.txt")
        return None


def analyze_price_factors():
    """
    Focused analysis on house price factors.
    """
    print("Analyzing House Price Factors...")
    
    # Create sample data
    from create_sample_data import create_house_price_dataset
    df = create_house_price_dataset(800)
    
    # Initialize and run
    generator = TabularInsightGenerator(verbose=False)
    
    # Quick pipeline
    generator.load_dataframe(df, 'house_price')
    generator.preprocess_data()
    generator.train_models(['random_forest', 'xgboost'])
    generator.generate_explanations()
    
    # Get feature importance
    importance = generator.get_feature_importance('shap')
    
    print("\\nTop 5 House Price Factors:")
    for i, (feature, score) in enumerate(list(importance.items())[:5]):
        percentage = (score / sum(importance.values())) * 100
        print(f"{i+1}. {feature}: {percentage:.1f}% contribution")
    
    # Generate insights
    insights = generator.generate_insights('comprehensive')
    print("\\nPrice Analysis Insights:")
    print(insights)
    
    return generator


def price_prediction_analysis():
    """
    Analyze predictions for different house types.
    """
    print("House Price Prediction Analysis...")
    
    # Create focused dataset
    from create_sample_data import create_house_price_dataset
    df = create_house_price_dataset(600)
    
    generator = TabularInsightGenerator(verbose=False)
    generator.load_dataframe(df, 'house_price')
    generator.preprocess_data()
    generator.train_models(['random_forest'])
    
    # Analyze different house segments
    best_model = generator.model_trainer.best_model
    X_test = generator.processed_data['X_test']
    y_test = generator.processed_data['y_test']
    predictions = best_model.predict(X_test)
    
    # Create analysis DataFrame
    test_df = df.iloc[generator.data_processor.scaler.fit_transform(df.drop('house_price', axis=1)).shape[0] - len(X_test):]
    test_df = test_df.reset_index(drop=True)
    
    analysis_df = pd.DataFrame({
        'predicted_price': predictions,
        'actual_price': y_test,
        'price_error': np.abs(predictions - y_test),
        'sqft_living': test_df['sqft_living'].values[:len(predictions)],
        'bedrooms': test_df['bedrooms'].values[:len(predictions)],
        'neighborhood_type': test_df['neighborhood_type'].values[:len(predictions)]
    })
    
    print("\\nPrediction Accuracy by House Size:")
    size_groups = pd.cut(analysis_df['sqft_living'], bins=3, labels=['Small', 'Medium', 'Large'])
    accuracy_by_size = analysis_df.groupby(size_groups)['price_error'].mean()
    for size, error in accuracy_by_size.items():
        print(f"{size}: Average error ${error:,.0f}")
    
    print("\\nPrediction Accuracy by Neighborhood:")
    accuracy_by_neighborhood = analysis_df.groupby('neighborhood_type')['price_error'].mean()
    for neighborhood, error in accuracy_by_neighborhood.items():
        print(f"{neighborhood}: Average error ${error:,.0f}")
    
    return analysis_df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='TabuLens Regression Demo')
    parser.add_argument('--factors', action='store_true', help='Analyze price factors')
    parser.add_argument('--analysis', action='store_true', help='Run prediction analysis')
    args = parser.parse_args()
    
    if args.factors:
        analyze_price_factors()
    elif args.analysis:
        price_prediction_analysis()
    else:
        main()