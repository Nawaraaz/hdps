import os
import pickle
import json
import logging
from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np
from datetime import datetime


def setup_logging(log_file: Optional[str] = None) -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        log_file: Optional path to log file. If None, logs to console only.
        
    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger('heart_disease_prediction')
    logger.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def save_pickle(obj: Any, filepath: str) -> None:
    """
    Save an object to a pickle file.
    
    Args:
        obj: Object to save.
        filepath: Path where to save the pickle file.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)
    print(f"✓ Saved: {filepath}")


def load_pickle(filepath: str) -> Any:
    """
    Load an object from a pickle file.
    
    Args:
        filepath: Path to the pickle file.
        
    Returns:
        Loaded object.
        
    Raises:
        FileNotFoundError: If the file doesn't exist.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    with open(filepath, 'rb') as f:
        obj = pickle.load(f)
    return obj


def save_json(data: Dict, filepath: str) -> None:
    """
    Save a dictionary to a JSON file.
    
    Args:
        data: Dictionary to save.
        filepath: Path where to save the JSON file.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"✓ Saved: {filepath}")


def load_json(filepath: str) -> Dict:
    """
    Load a dictionary from a JSON file.
    
    Args:
        filepath: Path to the JSON file.
        
    Returns:
        Loaded dictionary.
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data


def create_directory(path: str) -> None:
    """
    Create a directory if it doesn't exist.
    
    Args:
        path: Directory path to create.
    """
    os.makedirs(path, exist_ok=True)


def get_timestamp() -> str:
    """
    Get current timestamp as a formatted string.
    
    Returns:
        Timestamp string in format YYYYMMDD_HHMMSS.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def print_section_header(title: str, char: str = "=") -> None:
    """
    Print a formatted section header.
    
    Args:
        title: Title text to display.
        char: Character to use for the border.
    """
    border = char * 80
    print(f"\n{border}")
    print(f"{title.center(80)}")
    print(f"{border}\n")


def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> bool:
    """
    Validate that a DataFrame contains required columns.
    
    Args:
        df: DataFrame to validate.
        required_columns: List of required column names.
        
    Returns:
        True if all required columns are present, False otherwise.
    """
    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        print(f"⚠ Missing columns: {missing_cols}")
        return False
    return True


def detect_outliers_iqr(data: pd.Series, threshold: float = 1.5) -> pd.Series:
    """
    Detect outliers using the Interquartile Range (IQR) method.
    
    Args:
        data: Series containing numerical data.
        threshold: IQR multiplier for outlier detection (default: 1.5).
        
    Returns:
        Boolean series indicating outliers (True = outlier).
    """
    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - threshold * IQR
    upper_bound = Q3 + threshold * IQR
    
    return (data < lower_bound) | (data > upper_bound)


def handle_outliers(df: pd.DataFrame, columns: List[str], 
                   method: str = 'clip') -> pd.DataFrame:
    """
    Handle outliers in specified columns.
    
    Args:
        df: DataFrame to process.
        columns: List of column names to check for outliers.
        method: Method to handle outliers ('clip' or 'remove').
        
    Returns:
        DataFrame with outliers handled.
    """
    df_copy = df.copy()
    
    for col in columns:
        if col not in df_copy.columns:
            continue
            
        outliers = detect_outliers_iqr(df_copy[col])
        n_outliers = outliers.sum()
        
        if n_outliers > 0:
            print(f"  {col}: {n_outliers} outliers detected")
            
            if method == 'clip':
                Q1 = df_copy[col].quantile(0.25)
                Q3 = df_copy[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                df_copy[col] = df_copy[col].clip(lower_bound, upper_bound)
            elif method == 'remove':
                df_copy = df_copy[~outliers]
    
    return df_copy


def calculate_missing_percentage(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate percentage of missing values for each column.
    
    Args:
        df: DataFrame to analyze.
        
    Returns:
        DataFrame with missing value statistics.
    """
    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df)) * 100
    
    missing_df = pd.DataFrame({
        'Missing_Count': missing_count,
        'Missing_Percent': missing_percent
    })
    
    return missing_df[missing_df['Missing_Count'] > 0].sort_values(
        'Missing_Percent', ascending=False
    )


def convert_numpy_types(obj: Any) -> Any:
    """
    Convert numpy types to Python native types for JSON serialization.
    
    Args:
        obj: Object to convert.
        
    Returns:
        Converted object with native Python types.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    return obj


def format_metrics_report(metrics: Dict[str, float], title: str = "Model Metrics") -> str:
    """
    Format metrics dictionary into a readable report string.
    
    Args:
        metrics: Dictionary of metric names and values.
        title: Title for the report.
        
    Returns:
        Formatted string report.
    """
    report = f"\n{'='*50}\n{title.center(50)}\n{'='*50}\n"
    for metric_name, value in metrics.items():
        if isinstance(value, float):
            report += f"{metric_name:.<40} {value:.4f}\n"
        else:
            report += f"{metric_name:.<40} {value}\n"
    report += "="*50 + "\n"
    return report