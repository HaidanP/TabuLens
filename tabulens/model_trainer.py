"""
Machine learning model training module for TabuLens.
Supports multiple algorithms for both classification and regression tasks.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVC, SVR
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    mean_squared_error, mean_absolute_error, r2_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import cross_val_score, GridSearchCV
import xgboost as xgb
import lightgbm as lgb
from typing import Dict, Any, Optional, Tuple, List
import warnings

warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Handles training and evaluation of multiple ML models for tabular data.
    """
    
    def __init__(self, task_type: str):
        """
        Initialize the model trainer.
        
        Args:
            task_type: Either 'classification' or 'regression'
        """
        self.task_type = task_type
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = []
        self.training_history = {}
        
        # Initialize available models based on task type
        self._initialize_models()
    
    def _initialize_models(self):
        """
        Initialize available models based on task type.
        """
        if self.task_type == 'classification':
            self.available_models = {
                'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
                'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
                'xgboost': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
                'lightgbm': lgb.LGBMClassifier(random_state=42, verbose=-1),
                'svm': SVC(random_state=42, probability=True)
            }
        else:  # regression
            self.available_models = {
                'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
                'linear_regression': LinearRegression(),
                'xgboost': xgb.XGBRegressor(random_state=42),
                'lightgbm': lgb.LGBMRegressor(random_state=42, verbose=-1),
                'svm': SVR()
            }
    
    def train_single_model(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray,
                          X_test: np.ndarray, y_test: np.ndarray,
                          feature_names: List[str],
                          hyperparameter_tuning: bool = False) -> Dict[str, Any]:
        """
        Train a single model and evaluate its performance.
        
        Args:
            model_name: Name of the model to train
            X_train: Training features
            y_train: Training targets
            X_test: Test features  
            y_test: Test targets
            feature_names: List of feature names
            hyperparameter_tuning: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary containing model performance metrics
        """
        if model_name not in self.available_models:
            raise ValueError(f"Model '{model_name}' not available. Choose from: {list(self.available_models.keys())}")
        
        self.feature_names = feature_names
        
        # Get the model
        model = self.available_models[model_name]
        
        # Hyperparameter tuning if requested
        if hyperparameter_tuning:
            model = self._tune_hyperparameters(model, model_name, X_train, y_train)
        
        # Train the model
        print(f"Training {model_name}...")
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred)
        
        # Store model and results
        self.models[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred
        }
        
        self.training_history[model_name] = {
            'train_shape': X_train.shape,
            'test_shape': X_test.shape,
            'hyperparameter_tuning': hyperparameter_tuning,
            'metrics': metrics
        }
        
        print(f"{model_name} training completed.")
        self._print_metrics(model_name, metrics)
        
        # Select as best model (important for single model training)
        self._select_best_model()
        
        return metrics
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray,
                        feature_names: List[str],
                        hyperparameter_tuning: bool = False) -> Dict[str, Dict[str, Any]]:
        """
        Train all available models and compare their performance.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_test: Test features
            y_test: Test targets
            feature_names: List of feature names
            hyperparameter_tuning: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary containing all model results
        """
        self.feature_names = feature_names
        all_results = {}
        
        print(f"Training {len(self.available_models)} models for {self.task_type} task...")
        print("-" * 60)
        
        for model_name in self.available_models.keys():
            try:
                metrics = self.train_single_model(
                    model_name, X_train, y_train, X_test, y_test, 
                    feature_names, hyperparameter_tuning
                )
                all_results[model_name] = metrics
                print("-" * 60)
            except Exception as e:
                print(f"Error training {model_name}: {str(e)}")
                continue
        
        # Select best model
        self._select_best_model()
        
        return all_results
    
    def _tune_hyperparameters(self, model, model_name: str, X_train: np.ndarray, y_train: np.ndarray):
        """
        Perform hyperparameter tuning for a model.
        """
        param_grids = self._get_param_grids()
        
        if model_name not in param_grids:
            return model
        
        print(f"Tuning hyperparameters for {model_name}...")
        
        # Use appropriate scoring metric
        scoring = 'accuracy' if self.task_type == 'classification' else 'neg_mean_squared_error'
        
        grid_search = GridSearchCV(
            model, param_grids[model_name], 
            cv=5, scoring=scoring, n_jobs=-1, verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        print(f"Best parameters for {model_name}: {grid_search.best_params_}")
        
        return grid_search.best_estimator_
    
    def _get_param_grids(self) -> Dict[str, Dict]:
        """
        Get parameter grids for hyperparameter tuning.
        """
        if self.task_type == 'classification':
            return {
                'random_forest': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [None, 10, 20],
                    'min_samples_split': [2, 5]
                },
                'logistic_regression': {
                    'C': [0.1, 1, 10],
                    'penalty': ['l1', 'l2']
                },
                'xgboost': {
                    'n_estimators': [50, 100],
                    'max_depth': [3, 6],
                    'learning_rate': [0.1, 0.2]
                }
            }
        else:  # regression
            return {
                'random_forest': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [None, 10, 20],
                    'min_samples_split': [2, 5]
                },
                'linear_regression': {},
                'xgboost': {
                    'n_estimators': [50, 100],
                    'max_depth': [3, 6],
                    'learning_rate': [0.1, 0.2]
                }
            }
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate performance metrics based on task type.
        """
        if self.task_type == 'classification':
            return {
                'accuracy': accuracy_score(y_true, y_pred),
                'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
                'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
                'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
            }
        else:  # regression
            return {
                'mse': mean_squared_error(y_true, y_pred),
                'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
                'mae': mean_absolute_error(y_true, y_pred),
                'r2_score': r2_score(y_true, y_pred)
            }
    
    def _print_metrics(self, model_name: str, metrics: Dict[str, float]):
        """
        Print model performance metrics.
        """
        print(f"\n{model_name.upper()} Performance:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    def _select_best_model(self):
        """
        Select the best performing model based on primary metric.
        """
        if not self.models:
            return
        
        # Define primary metric for each task type
        primary_metric = 'accuracy' if self.task_type == 'classification' else 'r2_score'
        
        best_score = float('-inf')
        
        for model_name, model_data in self.models.items():
            if self.task_type == 'regression' and primary_metric == 'r2_score':
                score = model_data['metrics'].get(primary_metric, float('-inf'))
            else:
                score = model_data['metrics'].get(primary_metric, 0)
            
            if score > best_score:
                best_score = score
                self.best_model = model_data['model']
                self.best_model_name = model_name
        
        print(f"\nBest Model: {self.best_model_name}")
        print(f"Best {primary_metric}: {best_score:.4f}")
    
    def get_model_comparison(self) -> pd.DataFrame:
        """
        Get a comparison of all trained models.
        
        Returns:
            DataFrame with model comparison
        """
        if not self.models:
            return pd.DataFrame()
        
        comparison_data = []
        for model_name, model_data in self.models.items():
            row = {'Model': model_name}
            row.update(model_data['metrics'])
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        df = df.set_index('Model')
        
        return df.round(4)
    
    def get_feature_importance(self, model_name: Optional[str] = None) -> Dict[str, float]:
        """
        Get feature importance from a trained model.
        
        Args:
            model_name: Name of the model (uses best model if None)
            
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if model_name is None:
            if self.best_model is None:
                raise ValueError("No trained models available")
            model = self.best_model
            model_name = self.best_model_name
        else:
            if model_name not in self.models:
                raise ValueError(f"Model '{model_name}' not found")
            model = self.models[model_name]['model']
        
        # Extract feature importance based on model type
        if hasattr(model, 'feature_importances_'):
            importance_scores = model.feature_importances_
        elif hasattr(model, 'coef_'):
            # For linear models, use absolute coefficients
            if len(model.coef_.shape) > 1:
                importance_scores = np.abs(model.coef_[0])
            else:
                importance_scores = np.abs(model.coef_)
        else:
            raise ValueError(f"Model '{model_name}' does not support feature importance extraction")
        
        # Create feature importance dictionary
        feature_importance = dict(zip(self.feature_names, importance_scores))
        
        # Sort by importance (descending)
        feature_importance = dict(sorted(feature_importance.items(), 
                                       key=lambda x: x[1], reverse=True))
        
        return feature_importance
    
    def cross_validate_model(self, model_name: str, X: np.ndarray, y: np.ndarray, 
                           cv: int = 5) -> Dict[str, Any]:
        """
        Perform cross-validation on a specific model.
        
        Args:
            model_name: Name of the model to cross-validate
            X: Feature matrix
            y: Target vector
            cv: Number of cross-validation folds
            
        Returns:
            Dictionary with cross-validation results
        """
        if model_name not in self.available_models:
            raise ValueError(f"Model '{model_name}' not available")
        
        model = self.available_models[model_name]
        
        # Choose scoring metric
        scoring = 'accuracy' if self.task_type == 'classification' else 'neg_mean_squared_error'
        
        # Perform cross-validation
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
        
        results = {
            'cv_scores': cv_scores,
            'mean_score': cv_scores.mean(),
            'std_score': cv_scores.std(),
            'scoring_metric': scoring
        }
        
        print(f"\nCross-validation results for {model_name}:")
        print(f"Mean {scoring}: {results['mean_score']:.4f} (+/- {results['std_score']*2:.4f})")
        
        return results
    
    def get_model_summary(self) -> Dict[str, Any]:
        """
        Get a summary of all training results.
        
        Returns:
            Dictionary with training summary
        """
        return {
            'task_type': self.task_type,
            'models_trained': list(self.models.keys()),
            'best_model': self.best_model_name,
            'feature_names': self.feature_names,
            'num_features': len(self.feature_names),
            'training_history': self.training_history
        }