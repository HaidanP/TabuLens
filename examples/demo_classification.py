"""
Demonstration script for TabuLens classification capabilities.
Uses the loan approval dataset to showcase the complete pipeline.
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
    Demonstrate TabuLens classification capabilities.
    """
    print("=" * 60)
    print("TABULENS CLASSIFICATION DEMO")
    print("Dataset: Loan Approval Prediction")
    print("=" * 60)
    
    # Initialize TabuLens
    generator = TabularInsightGenerator(verbose=True)
    
    # Check if sample data exists
    data_path = 'examples/loan_approval_data.csv'
    if not os.path.exists(data_path):
        print("Sample data not found. Creating it first...")
        from create_sample_data import create_loan_approval_dataset
        loan_data = create_loan_approval_dataset(1000)
        loan_data.to_csv(data_path, index=False)
        print(f"Sample data created: {data_path}")
    
    try:
        # Run the complete pipeline
        results = generator.run_full_pipeline(
            data_path=data_path,
            target_column='loan_approved',
            preprocess_params={
                'handle_missing': 'impute',
                'encode_categorical': 'label',
                'scale_features': True,
                'test_size': 0.2
            },
            model_params={
                'model_names': ['random_forest', 'xgboost', 'logistic_regression'],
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
        
        # Export results
        output_dir = 'examples/loan_approval_results'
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
        print(f"  Top 3 Features: {', '.join(shap_top_3)}")
        
        return results
        
    except Exception as e:
        print(f"\\nError running demo: {str(e)}")
        print("Please ensure all dependencies are installed: pip install -r requirements.txt")
        return None


def quick_demo():
    """
    Quick demonstration with minimal output.
    """
    print("Running Quick TabuLens Classification Demo...")
    
    # Create sample data
    from create_sample_data import create_loan_approval_dataset
    df = create_loan_approval_dataset(500)
    
    # Initialize and run
    generator = TabularInsightGenerator(verbose=False)
    
    # Load data
    generator.load_dataframe(df, 'loan_approved')
    
    # Preprocess
    generator.preprocess_data()
    
    # Train best model only
    generator.train_models(['random_forest'])
    
    # Generate explanations
    generator.generate_explanations(use_lime=False)  # SHAP only for speed
    
    # Generate insights
    insights = generator.generate_insights('quick')
    
    print("\\nQuick Insights:")
    print(insights)
    
    return generator


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='TabuLens Classification Demo')
    parser.add_argument('--quick', action='store_true', help='Run quick demo')
    args = parser.parse_args()
    
    if args.quick:
        quick_demo()
    else:
        main()