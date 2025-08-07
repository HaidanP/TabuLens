"""
Model explainability module for TabuLens using SHAP and LIME.
Provides feature importance analysis and individual prediction explanations.
"""

import numpy as np
import pandas as pd
import shap
import lime
from lime.lime_tabular import LimeTabularExplainer
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Any, Optional, Tuple, Union
import warnings

warnings.filterwarnings('ignore')


class ShapExplainer:
    """
    SHAP-based explainability for machine learning models.
    """
    
    def __init__(self, model, X_train: np.ndarray, feature_names: List[str], task_type: str):
        """
        Initialize SHAP explainer.
        
        Args:
            model: Trained ML model
            X_train: Training data for background
            feature_names: List of feature names
            task_type: 'classification' or 'regression'
        """
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.task_type = task_type
        self.explainer = None
        self.shap_values = None
        self._initialize_explainer()
    
    def _initialize_explainer(self):
        """
        Initialize the appropriate SHAP explainer based on model type.
        """
        try:
            # Try TreeExplainer first (works with tree-based models)
            if hasattr(self.model, 'feature_importances_'):
                self.explainer = shap.TreeExplainer(self.model)
                self.explainer_type = 'tree'
            else:
                # Use KernelExplainer for other models
                self.explainer = shap.KernelExplainer(
                    self.model.predict, 
                    shap.sample(self.X_train, min(100, len(self.X_train)))
                )
                self.explainer_type = 'kernel'
                
            print(f"SHAP {self.explainer_type} explainer initialized successfully")
            
        except Exception as e:
            print(f"Error initializing SHAP explainer: {str(e)}")
            # Fallback to KernelExplainer
            try:
                self.explainer = shap.KernelExplainer(
                    self.model.predict, 
                    shap.sample(self.X_train, min(50, len(self.X_train)))
                )
                self.explainer_type = 'kernel'
                print("Fallback to SHAP Kernel explainer successful")
            except Exception as e2:
                print(f"Failed to initialize SHAP explainer: {str(e2)}")
                self.explainer = None
    
    def compute_shap_values(self, X_test: np.ndarray) -> np.ndarray:
        """
        Compute SHAP values for test data.
        
        Args:
            X_test: Test data
            
        Returns:
            SHAP values array
        """
        if self.explainer is None:
            raise ValueError("SHAP explainer not initialized")
        
        print("Computing SHAP values...")
        
        try:
            if self.explainer_type == 'tree':
                self.shap_values = self.explainer.shap_values(X_test)
            else:
                # For kernel explainer, limit samples for efficiency
                sample_size = min(50, len(X_test))
                sample_indices = np.random.choice(len(X_test), sample_size, replace=False)
                X_sample = X_test[sample_indices]
                self.shap_values = self.explainer.shap_values(X_sample)
            
            # Handle multi-class classification
            if isinstance(self.shap_values, list):
                # For binary classification, use positive class
                if len(self.shap_values) == 2:
                    self.shap_values = self.shap_values[1]
                else:
                    # For multi-class, use the first class for now
                    self.shap_values = self.shap_values[0]
            
            print(f"SHAP values computed for {self.shap_values.shape[0]} samples")
            return self.shap_values
            
        except Exception as e:
            print(f"Error computing SHAP values: {str(e)}")
            return None
    
    def get_global_feature_importance(self) -> Dict[str, float]:
        """
        Get global feature importance using SHAP values.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not computed. Call compute_shap_values first.")
        
        # Calculate mean absolute SHAP values for global importance
        importance_scores = np.abs(self.shap_values).mean(axis=0)
        
        # Ensure importance_scores is 1D
        if importance_scores.ndim > 1:
            importance_scores = importance_scores.flatten()
        
        # Create feature importance dictionary
        feature_importance = dict(zip(self.feature_names, importance_scores))
        
        # Sort by importance (descending)
        feature_importance = dict(sorted(feature_importance.items(), 
                                       key=lambda x: x[1], reverse=True))
        
        return feature_importance
    
    def get_local_explanation(self, instance_index: int) -> Dict[str, Any]:
        """
        Get SHAP explanation for a specific instance.
        
        Args:
            instance_index: Index of the instance to explain
            
        Returns:
            Dictionary with local explanation
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not computed. Call compute_shap_values first.")
        
        if instance_index >= len(self.shap_values):
            raise ValueError(f"Instance index {instance_index} out of range")
        
        instance_shap = self.shap_values[instance_index]
        
        # Create explanation dictionary
        explanation = {}
        for i, feature_name in enumerate(self.feature_names):
            explanation[feature_name] = instance_shap[i]
        
        # Sort by absolute contribution
        explanation = dict(sorted(explanation.items(), 
                                key=lambda x: abs(x[1]), reverse=True))
        
        return explanation
    
    def create_summary_plot(self, save_path: Optional[str] = None) -> None:
        """
        Create SHAP summary plot.
        
        Args:
            save_path: Optional path to save the plot
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not computed. Call compute_shap_values first.")
        
        plt.figure(figsize=(10, 8))
        
        # Create summary plot - this will only work if we have the corresponding X_test
        # For now, we'll create a simple feature importance bar plot
        importance = self.get_global_feature_importance()
        
        features = list(importance.keys())[:15]  # Top 15 features
        values = list(importance.values())[:15]
        
        plt.barh(range(len(features)), values)
        plt.yticks(range(len(features)), features)
        plt.xlabel('Mean |SHAP value|')
        plt.title('Feature Importance (SHAP)')
        plt.gca().invert_yaxis()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
        
        plt.show()
    
    def create_waterfall_plot(self, instance_index: int, save_path: Optional[str] = None) -> None:
        """
        Create SHAP waterfall plot for a specific instance.
        
        Args:
            instance_index: Index of the instance
            save_path: Optional path to save the plot
        """
        explanation = self.get_local_explanation(instance_index)
        
        # Create a simple waterfall-like visualization
        features = list(explanation.keys())[:10]  # Top 10 features
        values = list(explanation.values())[:10]
        
        colors = ['red' if v < 0 else 'blue' for v in values]
        
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(features)), values, color=colors)
        plt.yticks(range(len(features)), features)
        plt.xlabel('SHAP value')
        plt.title(f'SHAP Explanation for Instance {instance_index}')
        plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        plt.gca().invert_yaxis()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
        
        plt.show()


class LimeExplainer:
    """
    LIME-based explainability for machine learning models.
    """
    
    def __init__(self, model, X_train: np.ndarray, feature_names: List[str], task_type: str):
        """
        Initialize LIME explainer.
        
        Args:
            model: Trained ML model
            X_train: Training data
            feature_names: List of feature names
            task_type: 'classification' or 'regression'
        """
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.task_type = task_type
        self.explainer = None
        self._initialize_explainer()
    
    def _initialize_explainer(self):
        """
        Initialize LIME explainer.
        """
        try:
            mode = 'classification' if self.task_type == 'classification' else 'regression'
            
            self.explainer = LimeTabularExplainer(
                self.X_train,
                feature_names=self.feature_names,
                mode=mode,
                discretize_continuous=True,
                random_state=42
            )
            
            print("LIME explainer initialized successfully")
            
        except Exception as e:
            print(f"Error initializing LIME explainer: {str(e)}")
            self.explainer = None
    
    def explain_instance(self, instance: np.ndarray, num_features: int = 10) -> Dict[str, Any]:
        """
        Explain a single instance using LIME.
        
        Args:
            instance: Single instance to explain
            num_features: Number of features to include in explanation
            
        Returns:
            Dictionary with explanation
        """
        if self.explainer is None:
            raise ValueError("LIME explainer not initialized")
        
        try:
            # Get prediction function
            if self.task_type == 'classification':
                predict_fn = self.model.predict_proba
            else:
                predict_fn = self.model.predict
            
            # Generate explanation
            explanation = self.explainer.explain_instance(
                instance, 
                predict_fn,
                num_features=num_features
            )
            
            # Extract feature contributions
            lime_explanation = {}
            for feature, importance in explanation.as_list():
                lime_explanation[feature] = importance
            
            return {
                'explanation': lime_explanation,
                'score': explanation.score if hasattr(explanation, 'score') else None,
                'intercept': explanation.intercept if hasattr(explanation, 'intercept') else None
            }
            
        except Exception as e:
            print(f"Error generating LIME explanation: {str(e)}")
            return None
    
    def explain_multiple_instances(self, X_test: np.ndarray, 
                                 num_instances: int = 5, 
                                 num_features: int = 10) -> List[Dict[str, Any]]:
        """
        Explain multiple instances.
        
        Args:
            X_test: Test instances
            num_instances: Number of instances to explain
            num_features: Number of features per explanation
            
        Returns:
            List of explanations
        """
        explanations = []
        
        num_instances = min(num_instances, len(X_test))
        
        for i in range(num_instances):
            explanation = self.explain_instance(X_test[i], num_features)
            if explanation:
                explanations.append({
                    'instance_index': i,
                    'explanation': explanation
                })
        
        return explanations
    
    def get_feature_importance_from_explanations(self, explanations: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Aggregate feature importance across multiple LIME explanations.
        
        Args:
            explanations: List of LIME explanations
            
        Returns:
            Dictionary with aggregated feature importance
        """
        feature_importance = {}
        
        for explanation_data in explanations:
            explanation = explanation_data['explanation']['explanation']
            
            for feature, importance in explanation.items():
                if feature not in feature_importance:
                    feature_importance[feature] = []
                feature_importance[feature].append(abs(importance))
        
        # Calculate mean importance for each feature
        aggregated_importance = {}
        for feature, importances in feature_importance.items():
            aggregated_importance[feature] = np.mean(importances)
        
        # Sort by importance
        aggregated_importance = dict(sorted(aggregated_importance.items(), 
                                          key=lambda x: x[1], reverse=True))
        
        return aggregated_importance


class ExplainerComparison:
    """
    Compare explanations from different explainability methods.
    """
    
    def __init__(self, shap_explainer: ShapExplainer, lime_explainer: LimeExplainer):
        """
        Initialize explainer comparison.
        
        Args:
            shap_explainer: SHAP explainer instance
            lime_explainer: LIME explainer instance
        """
        self.shap_explainer = shap_explainer
        self.lime_explainer = lime_explainer
    
    def compare_feature_importance(self, X_test: np.ndarray, num_lime_instances: int = 10) -> Dict[str, Any]:
        """
        Compare global feature importance from SHAP and LIME.
        
        Args:
            X_test: Test data
            num_lime_instances: Number of instances for LIME aggregation
            
        Returns:
            Dictionary with comparison results
        """
        # Get SHAP importance
        if self.shap_explainer.shap_values is None:
            self.shap_explainer.compute_shap_values(X_test)
        
        shap_importance = self.shap_explainer.get_global_feature_importance()
        
        # Get LIME importance (aggregated)
        lime_explanations = self.lime_explainer.explain_multiple_instances(
            X_test, num_lime_instances
        )
        lime_importance = self.lime_explainer.get_feature_importance_from_explanations(
            lime_explanations
        )
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame({
            'SHAP_Importance': shap_importance,
            'LIME_Importance': lime_importance
        }).fillna(0)
        
        # Calculate correlation
        correlation = comparison_df['SHAP_Importance'].corr(comparison_df['LIME_Importance'])
        
        return {
            'comparison_df': comparison_df,
            'correlation': correlation,
            'shap_top_features': list(shap_importance.keys())[:10],
            'lime_top_features': list(lime_importance.keys())[:10]
        }
    
    def create_comparison_plot(self, comparison_data: Dict[str, Any], save_path: Optional[str] = None):
        """
        Create a plot comparing SHAP and LIME feature importance.
        
        Args:
            comparison_data: Output from compare_feature_importance
            save_path: Optional path to save the plot
        """
        df = comparison_data['comparison_df']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Scatter plot
        ax1.scatter(df['SHAP_Importance'], df['LIME_Importance'], alpha=0.6)
        ax1.set_xlabel('SHAP Importance')
        ax1.set_ylabel('LIME Importance')
        ax1.set_title(f'SHAP vs LIME Importance\n(Correlation: {comparison_data["correlation"]:.3f})')
        
        # Top features comparison
        top_features = df.head(10)
        x = range(len(top_features))
        width = 0.35
        
        ax2.bar([i - width/2 for i in x], top_features['SHAP_Importance'], 
               width, label='SHAP', alpha=0.7)
        ax2.bar([i + width/2 for i in x], top_features['LIME_Importance'], 
               width, label='LIME', alpha=0.7)
        
        ax2.set_xlabel('Features')
        ax2.set_ylabel('Importance')
        ax2.set_title('Top 10 Features Comparison')
        ax2.set_xticks(x)
        ax2.set_xticklabels(top_features.index, rotation=45)
        ax2.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
        
        plt.show()