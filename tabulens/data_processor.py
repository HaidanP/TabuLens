"""
Data processing and preprocessing module for TabuLens.
Handles data loading, cleaning, and feature engineering.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any, Optional, List
import warnings

warnings.filterwarnings('ignore')


class DataProcessor:
    """
    Handles data loading, preprocessing, and feature engineering for tabular data.
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.one_hot_encoder = None
        self.imputer_numeric = SimpleImputer(strategy='median')
        self.imputer_categorical = SimpleImputer(strategy='most_frequent')
        self.feature_names = []
        self.target_column = None
        self.task_type = None  # 'classification' or 'regression'
        
    def load_data(self, data_path: str, target_column: str) -> pd.DataFrame:
        """
        Load data from various file formats.
        
        Args:
            data_path: Path to the data file
            target_column: Name of the target column
            
        Returns:
            Loaded DataFrame
        """
        try:
            if data_path.endswith('.csv'):
                df = pd.read_csv(data_path)
            elif data_path.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(data_path)
            elif data_path.endswith('.json'):
                df = pd.read_json(data_path)
            else:
                raise ValueError(f"Unsupported file format: {data_path}")
                
            if target_column not in df.columns:
                raise ValueError(f"Target column '{target_column}' not found in data")
                
            self.target_column = target_column
            self._detect_task_type(df[target_column])
            
            print(f"Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
            print(f"Task type detected: {self.task_type}")
            
            return df
            
        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")
    
    def _detect_task_type(self, target_series: pd.Series) -> None:
        """
        Automatically detect if the task is classification or regression.
        """
        if target_series.dtype in ['object', 'bool'] or target_series.nunique() <= 10:
            self.task_type = 'classification'
        else:
            self.task_type = 'regression'
    
    def analyze_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform exploratory data analysis and return insights.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary containing data analysis results
        """
        analysis = {
            'shape': df.shape,
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.to_dict(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_columns': df.select_dtypes(include=['object']).columns.tolist(),
            'target_distribution': df[self.target_column].value_counts().to_dict() if self.task_type == 'classification' else {
                'mean': df[self.target_column].mean(),
                'std': df[self.target_column].std(),
                'min': df[self.target_column].min(),
                'max': df[self.target_column].max()
            }
        }
        
        return analysis
    
    def preprocess_data(self, df: pd.DataFrame, 
                       handle_missing: str = 'impute',
                       encode_categorical: str = 'label',
                       scale_features: bool = True) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Preprocess the data for machine learning.
        
        Args:
            df: Input DataFrame
            handle_missing: Strategy for missing values ('impute', 'drop')
            encode_categorical: Strategy for categorical variables ('label', 'onehot')
            scale_features: Whether to scale numerical features
            
        Returns:
            Tuple of (X, y, feature_names)
        """
        df_processed = df.copy()
        
        # Separate features and target
        X = df_processed.drop(columns=[self.target_column])
        y = df_processed[self.target_column]
        
        # Handle missing values
        if handle_missing == 'drop':
            # Drop rows with any missing values
            mask = ~(X.isnull().any(axis=1) | y.isnull())
            X = X[mask]
            y = y[mask]
        elif handle_missing == 'impute':
            # Impute missing values
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            categorical_cols = X.select_dtypes(include=['object']).columns
            
            if len(numeric_cols) > 0:
                X[numeric_cols] = self.imputer_numeric.fit_transform(X[numeric_cols])
            if len(categorical_cols) > 0:
                X[categorical_cols] = self.imputer_categorical.fit_transform(X[categorical_cols])
        
        # Encode categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        
        if len(categorical_cols) > 0:
            if encode_categorical == 'label':
                for col in categorical_cols:
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].astype(str))
                    self.label_encoders[col] = le
            elif encode_categorical == 'onehot':
                # One-hot encode categorical variables
                X_categorical = X[categorical_cols]
                X_numeric = X.drop(columns=categorical_cols)
                
                self.one_hot_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                X_categorical_encoded = self.one_hot_encoder.fit_transform(X_categorical)
                
                # Create feature names for one-hot encoded columns
                categorical_feature_names = []
                for i, col in enumerate(categorical_cols):
                    categories = self.one_hot_encoder.categories_[i]
                    categorical_feature_names.extend([f"{col}_{cat}" for cat in categories])
                
                # Combine numeric and categorical features
                X = np.column_stack([X_numeric.values, X_categorical_encoded])
                self.feature_names = X_numeric.columns.tolist() + categorical_feature_names
            else:
                raise ValueError("encode_categorical must be 'label' or 'onehot'")
        
        # If no categorical encoding was needed, use original column names
        if not hasattr(self, 'feature_names') or len(self.feature_names) == 0:
            self.feature_names = X.columns.tolist()
            X = X.values
        
        # Encode target variable for classification
        if self.task_type == 'classification':
            le_target = LabelEncoder()
            y = le_target.fit_transform(y)
            self.label_encoders['target'] = le_target
        
        # Scale features
        if scale_features:
            X = self.scaler.fit_transform(X)
        
        print(f"Data preprocessing completed:")
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        print(f"Feature names: {len(self.feature_names)} features")
        
        return X, y, self.feature_names
    
    def split_data(self, X: np.ndarray, y: np.ndarray, 
                   test_size: float = 0.2, 
                   random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into training and testing sets.
        
        Args:
            X: Feature matrix
            y: Target vector
            test_size: Proportion of data to use for testing
            random_state: Random state for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        return train_test_split(X, y, test_size=test_size, random_state=random_state, 
                               stratify=y if self.task_type == 'classification' else None)
    
    def get_feature_info(self) -> Dict[str, Any]:
        """
        Get information about processed features.
        
        Returns:
            Dictionary with feature information
        """
        return {
            'feature_names': self.feature_names,
            'num_features': len(self.feature_names),
            'task_type': self.task_type,
            'target_column': self.target_column,
            'encoders': {
                'has_label_encoders': len(self.label_encoders) > 0,
                'has_one_hot_encoder': self.one_hot_encoder is not None,
                'has_scaler': self.scaler is not None
            }
        }