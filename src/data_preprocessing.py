import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

from utils import (
    save_pickle, 
    load_pickle, 
    calculate_missing_percentage,
    handle_outliers,
    print_section_header
)


class DataPreprocessor:
    """
    A class for preprocessing heart disease datasets.
    
    Handles missing values, outlier treatment, encoding, scaling,
    and train-test splitting.
    """
    
    def __init__(self, dataset_name: str):
        """
        Initialize the preprocessor.
        
        Args:
            dataset_name: Name of the dataset ('uci' or 'framingham').
        """
        self.dataset_name = dataset_name
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None
        self.target_column = None
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load dataset from CSV file.
        
        Args:
            filepath: Path to the CSV file.
            
        Returns:
            Loaded DataFrame.
        """
        print(f"📂 Loading data from: {filepath}")
        df = pd.read_csv(filepath)
        print(f"✓ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'median') -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame.
            strategy: Strategy for handling missing values ('median', 'mean', 'mode', 'drop').
            
        Returns:
            DataFrame with missing values handled.
        """
        print_section_header("Handling Missing Values")
        
        missing_info = calculate_missing_percentage(df)
        if len(missing_info) > 0:
            print("Missing values detected:")
            print(missing_info)
            print()
            
            df_clean = df.copy()
            
            for col in missing_info.index:
                missing_pct = missing_info.loc[col, 'Missing_Percent']
                
                # Drop column if more than 50% missing
                if missing_pct > 50:
                    print(f"  Dropping {col} (>{missing_pct:.1f}% missing)")
                    df_clean = df_clean.drop(columns=[col])
                    continue
                
                # Handle based on strategy
                if df_clean[col].dtype in ['int64', 'float64']:
                    if strategy == 'median':
                        fill_value = df_clean[col].median()
                    elif strategy == 'mean':
                        fill_value = df_clean[col].mean()
                    else:
                        fill_value = df_clean[col].mode()[0]
                    
                    df_clean[col].fillna(fill_value, inplace=True)
                    print(f"  Filled {col} with {strategy}: {fill_value:.2f}")
                else:
                    # For categorical columns, use mode
                    fill_value = df_clean[col].mode()[0]
                    df_clean[col].fillna(fill_value, inplace=True)
                    print(f"  Filled {col} with mode: {fill_value}")
            
            print(f"\n✓ Missing values handled. Remaining: {df_clean.isnull().sum().sum()}")
            return df_clean
        else:
            print("✓ No missing values detected.")
            return df
    
    def detect_and_handle_outliers(self, df: pd.DataFrame, 
                                   numerical_cols: List[str],
                                   method: str = 'clip') -> pd.DataFrame:
        """
        Detect and handle outliers in numerical columns.
        
        Args:
            df: Input DataFrame.
            numerical_cols: List of numerical column names.
            method: Method to handle outliers ('clip' or 'remove').
            
        Returns:
            DataFrame with outliers handled.
        """
        print_section_header("Handling Outliers")
        df_clean = handle_outliers(df, numerical_cols, method=method)
        print(f"✓ Outliers handled using {method} method")
        return df_clean
    
    def encode_categorical_features(self, df: pd.DataFrame, 
                                   categorical_cols: List[str]) -> pd.DataFrame:
        """
        Encode categorical features using LabelEncoder.
        
        Args:
            df: Input DataFrame.
            categorical_cols: List of categorical column names.
            
        Returns:
            DataFrame with encoded categorical features.
        """
        print_section_header("Encoding Categorical Features")
        df_encoded = df.copy()
        
        for col in categorical_cols:
            if col in df_encoded.columns:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                self.label_encoders[col] = le
                print(f"  Encoded {col}: {len(le.classes_)} classes")
        
        print(f"✓ Encoded {len(categorical_cols)} categorical features")
        return df_encoded
    
    def scale_features(self, X_train: pd.DataFrame, 
                      X_test: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Scale features using StandardScaler.
        
        Args:
            X_train: Training features.
            X_test: Testing features.
            
        Returns:
            Tuple of (scaled_X_train, scaled_X_test).
        """
        print_section_header("Scaling Features")
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"✓ Features scaled using StandardScaler")
        print(f"  Training set: {X_train_scaled.shape}")
        print(f"  Testing set: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled
    
    def prepare_uci_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare UCI Heart Disease dataset with dataset-specific processing.
        
        Args:
            df: Raw UCI dataset.
            
        Returns:
            Processed DataFrame ready for modeling.
        """
        print_section_header("Preparing UCI Heart Disease Dataset")
        
        # Handle missing values
        df = self.handle_missing_values(df, strategy='median')
        
        # Define numerical columns for outlier detection
        numerical_cols = [
            'age', 'resting_blood_pressure', 'cholestoral', 
            'Max_heart_rate', 'oldpeak'
        ]
        
        # Handle outliers
        df = self.detect_and_handle_outliers(df, numerical_cols, method='clip')
        
        # Encode categorical features if needed
        categorical_cols = []
        for col in df.columns:
            if df[col].dtype == 'object' and col != 'target':
                categorical_cols.append(col)
        
        if categorical_cols:
            df = self.encode_categorical_features(df, categorical_cols)
        
        # Ensure target is binary (0 or 1)
        if 'target' in df.columns:
            df['target'] = (df['target'] > 0).astype(int)
            print(f"✓ Target binarized: {df['target'].value_counts().to_dict()}")
        
        print("✓ UCI dataset preparation complete")
        return df
    
    def prepare_framingham_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare Framingham Heart Study dataset with dataset-specific processing.
        
        Args:
            df: Raw Framingham dataset.
            
        Returns:
            Processed DataFrame ready for modeling.
        """
        print_section_header("Preparing Framingham Heart Study Dataset")
        
        # Handle missing values
        df = self.handle_missing_values(df, strategy='median')
        
        # Define numerical columns for outlier detection
        numerical_cols = [
            'age', 'cigsPerDay', 'totChol', 'sysBP', 
            'diaBP', 'BMI', 'heartRate', 'glucose'
        ]
        
        # Only use columns that exist
        numerical_cols = [col for col in numerical_cols if col in df.columns]
        
        # Handle outliers
        df = self.detect_and_handle_outliers(df, numerical_cols, method='clip')
        
        # Encode categorical features if needed
        categorical_cols = []
        for col in df.columns:
            if df[col].dtype == 'object' and col != 'TenYearCHD':
                categorical_cols.append(col)
        
        if categorical_cols:
            df = self.encode_categorical_features(df, categorical_cols)
        
        # Ensure target is binary
        if 'TenYearCHD' in df.columns:
            df['TenYearCHD'] = df['TenYearCHD'].astype(int)
            print(f"✓ Target distribution: {df['TenYearCHD'].value_counts().to_dict()}")
        
        print("✓ Framingham dataset preparation complete")
        return df
    
    def split_data(self, df: pd.DataFrame, target_col: str, 
                  test_size: float = 0.2, 
                  random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, 
                                                     pd.Series, pd.Series]:
        """
        Split data into training and testing sets.
        
        Args:
            df: Processed DataFrame.
            target_col: Name of the target column.
            test_size: Proportion of test set (default: 0.2).
            random_state: Random seed for reproducibility.
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test).
        """
        print_section_header("Splitting Data")
        
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        self.feature_columns = X.columns.tolist()
        self.target_column = target_col
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"✓ Data split complete:")
        print(f"  Training set: {X_train.shape[0]} samples")
        print(f"  Testing set: {X_test.shape[0]} samples")
        print(f"  Features: {X_train.shape[1]}")
        print(f"  Target distribution (train): {y_train.value_counts().to_dict()}")
        print(f"  Target distribution (test): {y_test.value_counts().to_dict()}")
        
        return X_train, X_test, y_train, y_test
    
    def preprocess_pipeline(self, filepath: str, target_col: str, 
                          dataset_type: str) -> Dict:
        """
        Complete preprocessing pipeline from raw data to train-test split.
        
        Args:
            filepath: Path to raw CSV file.
            target_col: Name of target column.
            dataset_type: Type of dataset ('uci' or 'framingham').
            
        Returns:
            Dictionary containing all processed data and artifacts.
        """
        print_section_header(f"PREPROCESSING PIPELINE: {dataset_type.upper()}")
        
        # Load data
        df = self.load_data(filepath)
        
        # Dataset-specific preparation
        if dataset_type == 'uci':
            df = self.prepare_uci_dataset(df)
        elif dataset_type == 'framingham':
            df = self.prepare_framingham_dataset(df)
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(df, target_col)
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        # Prepare output dictionary
        output = {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_test': y_test,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'original_df': df
        }
        
        print_section_header("PREPROCESSING COMPLETE")
        return output
    
    def save_artifacts(self, output_dir: str) -> None:
        """
        Save preprocessing artifacts (scaler, encoders, feature columns).
        
        Args:
            output_dir: Directory to save artifacts.
        """
        print_section_header("Saving Preprocessing Artifacts")
        
        # Save scaler
        scaler_path = f"{output_dir}/{self.dataset_name}_scaler.pkl"
        save_pickle(self.scaler, scaler_path)
        
        # Save feature columns
        features_path = f"{output_dir}/{self.dataset_name}_feature_columns.pkl"
        save_pickle(self.feature_columns, features_path)
        
        # Save label encoders if any
        if self.label_encoders:
            encoders_path = f"{output_dir}/{self.dataset_name}_encoders.pkl"
            save_pickle(self.label_encoders, encoders_path)
        
        print("✓ All artifacts saved successfully")


def preprocess_user_input(input_data: Dict, dataset_name: str, 
                         scaler_path: str, features_path: str) -> np.ndarray:
    """
    Preprocess user input for prediction.
    
    Args:
        input_data: Dictionary of user input features.
        dataset_name: Name of dataset ('uci' or 'framingham').
        scaler_path: Path to saved scaler.
        features_path: Path to saved feature columns.
        
    Returns:
        Scaled input array ready for prediction.
    """
    # Load artifacts
    scaler = load_pickle(scaler_path)
    feature_columns = load_pickle(features_path)
    
    # Create DataFrame from input
    input_df = pd.DataFrame([input_data])
    
    # Ensure all features are present
    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0  # Default value for missing features
    
    # Reorder columns to match training
    input_df = input_df[feature_columns]
    
    # Scale
    input_scaled = scaler.transform(input_df)
    
    return input_scaled


if __name__ == "__main__":
    # Example usage
    print("Data Preprocessing Module")
    print("This module is meant to be imported, not run directly.")