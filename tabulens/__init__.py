"""
TabuLens: ML-Powered Tabular Insight Generator

A comprehensive toolkit for training ML models on tabular data and generating
natural language explanations using SHAP and LIME explainability techniques.
"""

from .core import TabularInsightGenerator
from .data_processor import DataProcessor
from .model_trainer import ModelTrainer
from .explainer import ShapExplainer, LimeExplainer
from .insight_generator import InsightGenerator

__version__ = "1.0.0"
__author__ = "TabuLens Team"

__all__ = [
    "TabularInsightGenerator",
    "DataProcessor", 
    "ModelTrainer",
    "ShapExplainer",
    "LimeExplainer", 
    "InsightGenerator"
]