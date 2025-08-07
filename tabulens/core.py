"""
Core TabularInsightGenerator class - main interface for the TabuLens system.
Orchestrates the entire ML pipeline from data loading to insight generation.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple, Union
import warnings
import time
from pathlib import Path

from .data_processor import DataProcessor
from .model_trainer import ModelTrainer
from .explainer import ShapExplainer, LimeExplainer, ExplainerComparison
from .insight_generator import InsightGenerator

warnings.filterwarnings('ignore')


class TabularInsightGenerator:
    """
    Main class for the TabuLens ML-Powered Tabular Insight Generator.
    
    This class orchestrates the entire pipeline:
    1. Data loading and preprocessing
    2. Model training and evaluation
    3. Explainability analysis (SHAP/LIME)
    4. Natural language insight generation
    """
    
    def __init__(self, random_state: int = 42, verbose: bool = True):
        """
        Initialize the TabularInsightGenerator.
        
        Args:
            random_state: Random state for reproducibility
            verbose: Whether to print progress information
        """
        self.random_state = random_state
        self.verbose = verbose
        
        # Initialize components
        self.data_processor = DataProcessor()
        self.model_trainer = None
        self.shap_explainer = None
        self.lime_explainer = None
        self.insight_generator = None
        
        # Data storage
        self.raw_data = None
        self.processed_data = {}
        self.trained_models = {}
        self.explanations = {}
        self.insights = {}
        
        # Pipeline state
        self.pipeline_state = {
            'data_loaded': False,
            'data_processed': False,
            'models_trained': False,
            'explanations_computed': False,
            'insights_generated': False
        }
        
        if self.verbose:
            print("TabuLens Tabular Insight Generator initialized!")
    
    def load_data(self, data_path: str, target_column: str) -> pd.DataFrame:
        """
        Load data from file.
        
        Args:
            data_path: Path to the data file
            target_column: Name of the target column
            
        Returns:
            Loaded DataFrame
        """
        if self.verbose:
            print(f"Loading data from: {data_path}")
        
        self.raw_data = self.data_processor.load_data(data_path, target_column)
        self.pipeline_state['data_loaded'] = True
        
        if self.verbose:
            print(f"Data loaded successfully: {self.raw_data.shape}")
            print(f"Target column: {target_column}")
            print(f"Task type: {self.data_processor.task_type}")
        
        return self.raw_data
    
    def load_dataframe(self, df: pd.DataFrame, target_column: str) -> pd.DataFrame:
        """
        Load data from an existing DataFrame.
        
        Args:
            df: Input DataFrame
            target_column: Name of the target column
            
        Returns:
            The input DataFrame
        """
        if self.verbose:
            print("Loading data from DataFrame")
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in DataFrame")
        
        self.raw_data = df.copy()
        self.data_processor.target_column = target_column
        self.data_processor._detect_task_type(df[target_column])
        self.pipeline_state['data_loaded'] = True
        
        if self.verbose:
            print(f"Data loaded successfully: {self.raw_data.shape}")
            print(f"Target column: {target_column}")
            print(f"Task type: {self.data_processor.task_type}")
        
        return self.raw_data
    
    def analyze_data(self) -> Dict[str, Any]:
        """
        Perform exploratory data analysis.
        
        Returns:
            Dictionary with analysis results
        """
        if not self.pipeline_state['data_loaded']:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        if self.verbose:
            print("Performing data analysis...")
        
        analysis = self.data_processor.analyze_data(self.raw_data)
        
        if self.verbose:
            print("Data Analysis Summary:")
            print(f"  Shape: {analysis['shape']}")
            print(f"  Missing values: {sum(analysis['missing_values'].values())} total")
            print(f"  Numeric columns: {len(analysis['numeric_columns'])}")
            print(f"  Categorical columns: {len(analysis['categorical_columns'])}")
        
        return analysis
    
    def preprocess_data(self, 
                       handle_missing: str = 'impute',
                       encode_categorical: str = 'label',
                       scale_features: bool = True,
                       test_size: float = 0.2) -> Dict[str, Any]:
        """
        Preprocess the data for machine learning.
        
        Args:
            handle_missing: Strategy for missing values ('impute', 'drop')
            encode_categorical: Strategy for categorical variables ('label', 'onehot') 
            scale_features: Whether to scale numerical features
            test_size: Proportion of data for testing
            
        Returns:
            Dictionary with preprocessing results
        """
        if not self.pipeline_state['data_loaded']:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        if self.verbose:
            print("Preprocessing data...")
        
        # Preprocess data
        X, y, feature_names = self.data_processor.preprocess_data(
            self.raw_data, handle_missing, encode_categorical, scale_features
        )
        
        # Split data
        X_train, X_test, y_train, y_test = self.data_processor.split_data(
            X, y, test_size, self.random_state
        )
        
        # Store processed data
        self.processed_data = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': feature_names,
            'preprocessing_params': {
                'handle_missing': handle_missing,
                'encode_categorical': encode_categorical,
                'scale_features': scale_features,
                'test_size': test_size
            }
        }
        
        self.pipeline_state['data_processed'] = True
        
        if self.verbose:
            print(f"Data preprocessing completed!")
            print(f"  Training set: {X_train.shape}")
            print(f"  Test set: {X_test.shape}")
            print(f"  Features: {len(feature_names)}")
        
        return {
            'train_shape': X_train.shape,
            'test_shape': X_test.shape,
            'feature_count': len(feature_names),
            'feature_names': feature_names
        }
    
    def train_models(self, 
                    model_names: Optional[List[str]] = None,
                    hyperparameter_tuning: bool = False) -> Dict[str, Dict[str, Any]]:
        """
        Train machine learning models.
        
        Args:
            model_names: List of model names to train (None for all available)
            hyperparameter_tuning: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary with training results
        """
        if not self.pipeline_state['data_processed']:
            raise ValueError("Data not processed. Call preprocess_data() first.")
        
        if self.verbose:
            print("Training models...")
        
        # Initialize model trainer
        self.model_trainer = ModelTrainer(self.data_processor.task_type)
        
        # Train models
        if model_names is None:
            # Train all available models
            results = self.model_trainer.train_all_models(
                self.processed_data['X_train'],
                self.processed_data['y_train'],
                self.processed_data['X_test'],
                self.processed_data['y_test'],
                self.processed_data['feature_names'],
                hyperparameter_tuning
            )
        else:
            # Train specific models
            results = {}
            for model_name in model_names:
                result = self.model_trainer.train_single_model(
                    model_name,
                    self.processed_data['X_train'],
                    self.processed_data['y_train'],
                    self.processed_data['X_test'],
                    self.processed_data['y_test'],
                    self.processed_data['feature_names'],
                    hyperparameter_tuning
                )
                results[model_name] = result
        
        self.trained_models = results
        self.pipeline_state['models_trained'] = True
        
        if self.verbose:
            print(f"Model training completed!")
            if self.model_trainer.best_model_name:
                print(f"Best model: {self.model_trainer.best_model_name}")
        
        return results
    
    def generate_explanations(self, 
                            use_shap: bool = True,
                            use_lime: bool = True,
                            num_lime_instances: int = 10) -> Dict[str, Any]:
        """
        Generate model explanations using SHAP and/or LIME.
        
        Args:
            use_shap: Whether to use SHAP explanations
            use_lime: Whether to use LIME explanations
            num_lime_instances: Number of instances for LIME explanations
            
        Returns:
            Dictionary with explanation results
        """
        if not self.pipeline_state['models_trained']:
            raise ValueError("Models not trained. Call train_models() first.")
        
        if not (use_shap or use_lime):
            raise ValueError("At least one explanation method must be enabled.")
        
        if self.verbose:
            print("Generating model explanations...")
        
        # Get best model
        best_model = self.model_trainer.best_model
        if best_model is None:
            raise ValueError("No trained model available.")
        
        explanations = {}
        
        # SHAP explanations
        if use_shap:
            if self.verbose:
                print("Computing SHAP explanations...")
            
            self.shap_explainer = ShapExplainer(
                best_model,
                self.processed_data['X_train'],
                self.processed_data['feature_names'],
                self.data_processor.task_type
            )
            
            shap_values = self.shap_explainer.compute_shap_values(
                self.processed_data['X_test']
            )
            
            if shap_values is not None:
                explanations['shap'] = {
                    'values': shap_values,
                    'feature_importance': self.shap_explainer.get_global_feature_importance()
                }
        
        # LIME explanations
        if use_lime:
            if self.verbose:
                print("Computing LIME explanations...")
            
            self.lime_explainer = LimeExplainer(
                best_model,
                self.processed_data['X_train'],
                self.processed_data['feature_names'],
                self.data_processor.task_type
            )
            
            lime_explanations = self.lime_explainer.explain_multiple_instances(
                self.processed_data['X_test'],
                num_lime_instances
            )
            
            if lime_explanations:
                lime_importance = self.lime_explainer.get_feature_importance_from_explanations(
                    lime_explanations
                )
                
                explanations['lime'] = {
                    'explanations': lime_explanations,
                    'feature_importance': lime_importance
                }
        
        # Comparison if both methods used
        if use_shap and use_lime and 'shap' in explanations and 'lime' in explanations:
            if self.verbose:
                print("Comparing SHAP and LIME explanations...")
            
            comparison = ExplainerComparison(self.shap_explainer, self.lime_explainer)
            comparison_data = comparison.compare_feature_importance(
                self.processed_data['X_test'], num_lime_instances
            )
            explanations['comparison'] = comparison_data
        
        self.explanations = explanations
        self.pipeline_state['explanations_computed'] = True
        
        if self.verbose:
            print("Model explanations generated!")
            for method in explanations.keys():
                print(f"  {method.upper()} explanations available")
        
        return explanations
    
    def generate_insights(self, insight_type: str = 'comprehensive') -> str:
        """
        Generate natural language insights.
        
        Args:
            insight_type: Type of insights ('comprehensive', 'quick', 'comparison')
            
        Returns:
            Natural language insights text
        """
        if not self.pipeline_state['explanations_computed']:
            raise ValueError("Explanations not computed. Call generate_explanations() first.")
        
        if self.verbose:
            print(f"Generating {insight_type} insights...")
        
        # Initialize insight generator
        self.insight_generator = InsightGenerator(
            self.data_processor.task_type,
            self.data_processor.target_column
        )
        
        # Get primary feature importance (prefer SHAP, fallback to LIME)
        if 'shap' in self.explanations:
            feature_importance = self.explanations['shap']['feature_importance']
        elif 'lime' in self.explanations:
            feature_importance = self.explanations['lime']['feature_importance']
        else:
            # Fallback to model feature importance
            feature_importance = self.model_trainer.get_feature_importance()
        
        # Get model metrics
        model_metrics = self.trained_models.get(self.model_trainer.best_model_name, {})
        
        # Get local explanations for direction analysis
        local_explanations = None
        if 'lime' in self.explanations:
            local_explanations = self.explanations['lime']['explanations']
        
        # Get comparison data
        comparison_data = self.explanations.get('comparison')
        
        # Generate insights based on type
        if insight_type == 'comprehensive':
            insights_text = self.insight_generator.generate_comprehensive_insights(
                feature_importance, model_metrics, local_explanations, comparison_data
            )
        elif insight_type == 'quick':
            insights_text = self.insight_generator.generate_quick_insights(feature_importance)
        elif insight_type == 'comparison' and comparison_data:
            insights_text = self.insight_generator.generate_comparison_insights(comparison_data)
        else:
            # Default to comprehensive
            insights_text = self.insight_generator.generate_comprehensive_insights(
                feature_importance, model_metrics, local_explanations, comparison_data
            )
        
        self.insights[insight_type] = insights_text
        self.pipeline_state['insights_generated'] = True
        
        if self.verbose:
            print(f"{insight_type.capitalize()} insights generated!")
        
        return insights_text
    
    def run_full_pipeline(self,
                         data_path: Optional[str] = None,
                         df: Optional[pd.DataFrame] = None,
                         target_column: str = None,
                         preprocess_params: Optional[Dict] = None,
                         model_params: Optional[Dict] = None,
                         explanation_params: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Run the complete TabuLens pipeline.
        
        Args:
            data_path: Path to data file (if loading from file)
            df: DataFrame (if loading from DataFrame)
            target_column: Name of target column
            preprocess_params: Parameters for preprocessing
            model_params: Parameters for model training
            explanation_params: Parameters for explanations
            
        Returns:
            Dictionary with complete results
        """
        start_time = time.time()
        
        if self.verbose:
            print("=" * 60)
            print("STARTING TABULENS FULL PIPELINE")
            print("=" * 60)
        
        # Set default parameters
        preprocess_params = preprocess_params or {}
        model_params = model_params or {}
        explanation_params = explanation_params or {}
        
        results = {}
        
        try:
            # 1. Load data
            if data_path:
                results['data'] = self.load_data(data_path, target_column)
            elif df is not None:
                results['data'] = self.load_dataframe(df, target_column)
            else:
                raise ValueError("Either data_path or df must be provided")
            
            # 2. Analyze data
            results['analysis'] = self.analyze_data()
            
            # 3. Preprocess data
            results['preprocessing'] = self.preprocess_data(**preprocess_params)
            
            # 4. Train models
            results['training'] = self.train_models(**model_params)
            
            # 5. Generate explanations
            results['explanations'] = self.generate_explanations(**explanation_params)
            
            # 6. Generate insights
            results['insights_comprehensive'] = self.generate_insights('comprehensive')
            results['insights_quick'] = self.generate_insights('quick')
            
            if 'comparison' in self.explanations:
                results['insights_comparison'] = self.generate_insights('comparison')
            
            # Pipeline summary
            end_time = time.time()
            duration = end_time - start_time
            
            results['pipeline_summary'] = {
                'duration_seconds': duration,
                'pipeline_state': self.pipeline_state,
                'best_model': self.model_trainer.best_model_name,
                'task_type': self.data_processor.task_type,
                'target_column': self.data_processor.target_column,
                'feature_count': len(self.processed_data['feature_names']),
                'sample_count': len(results['data'])
            }
            
            if self.verbose:
                print("=" * 60)
                print("TABULENS PIPELINE COMPLETED SUCCESSFULLY!")
                print(f"Duration: {duration:.2f} seconds")
                print(f"Best Model: {self.model_trainer.best_model_name}")
                print("=" * 60)
            
            return results
            
        except Exception as e:
            if self.verbose:
                print(f"Pipeline failed: {str(e)}")
            raise e
    
    def get_model_comparison(self) -> pd.DataFrame:
        """
        Get comparison of all trained models.
        
        Returns:
            DataFrame with model comparison
        """
        if not self.pipeline_state['models_trained']:
            raise ValueError("Models not trained yet.")
        
        return self.model_trainer.get_model_comparison()
    
    def get_feature_importance(self, source: str = 'best') -> Dict[str, float]:
        """
        Get feature importance from different sources.
        
        Args:
            source: 'best' (best model), 'shap', 'lime', or specific model name
            
        Returns:
            Feature importance dictionary
        """
        if source == 'shap' and self.shap_explainer:
            return self.shap_explainer.get_global_feature_importance()
        elif source == 'lime' and 'lime' in self.explanations:
            return self.explanations['lime']['feature_importance']
        elif source == 'best' and self.model_trainer:
            return self.model_trainer.get_feature_importance()
        elif source in self.model_trainer.models:
            return self.model_trainer.get_feature_importance(source)
        else:
            raise ValueError(f"Invalid source: {source}")
    
    def export_results(self, output_dir: str) -> Dict[str, str]:
        """
        Export results to files.
        
        Args:
            output_dir: Directory to save results
            
        Returns:
            Dictionary with file paths
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        files_created = {}
        
        # Export model comparison
        if self.pipeline_state['models_trained']:
            comparison_df = self.get_model_comparison()
            comparison_path = output_path / 'model_comparison.csv'
            comparison_df.to_csv(comparison_path)
            files_created['model_comparison'] = str(comparison_path)
        
        # Export feature importance
        if self.pipeline_state['explanations_computed']:
            for source in ['shap', 'lime']:
                try:
                    importance = self.get_feature_importance(source)
                    importance_df = pd.DataFrame.from_dict(
                        importance, orient='index', columns=['importance']
                    )
                    importance_path = output_path / f'{source}_feature_importance.csv'
                    importance_df.to_csv(importance_path)
                    files_created[f'{source}_importance'] = str(importance_path)
                except:
                    continue
        
        # Export insights
        if self.pipeline_state['insights_generated']:
            for insight_type, insights_text in self.insights.items():
                insights_path = output_path / f'{insight_type}_insights.txt'
                with open(insights_path, 'w') as f:
                    f.write(insights_text)
                files_created[f'{insight_type}_insights'] = str(insights_path)
        
        if self.verbose:
            print(f"Results exported to: {output_dir}")
            for file_type, file_path in files_created.items():
                print(f"  {file_type}: {file_path}")
        
        return files_created
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """
        Get current pipeline status.
        
        Returns:
            Dictionary with pipeline status
        """
        return {
            'pipeline_state': self.pipeline_state,
            'data_shape': self.raw_data.shape if self.raw_data is not None else None,
            'task_type': getattr(self.data_processor, 'task_type', None),
            'target_column': getattr(self.data_processor, 'target_column', None),
            'best_model': getattr(self.model_trainer, 'best_model_name', None) if self.model_trainer else None,
            'available_explanations': list(self.explanations.keys()) if self.explanations else [],
            'available_insights': list(self.insights.keys()) if self.insights else []
        }