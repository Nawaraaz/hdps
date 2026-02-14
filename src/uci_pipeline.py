import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import DataPreprocessor
from model_training import train_pipeline
from explainability import generate_shap_explanations
from utils import print_section_header, create_directory


def perform_uci_eda(df: pd.DataFrame, save_dir: str) -> None:
    """
    Perform Exploratory Data Analysis for UCI dataset.
    
    Args:
        df: Raw UCI dataset.
        save_dir: Directory to save EDA visualizations.
    """
    print_section_header("EXPLORATORY DATA ANALYSIS: UCI HEART DISEASE")
    
    create_directory(save_dir)
    
    # 1. Data Overview
    print("📊 Dataset Overview:")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    print(f"\n  Data Types:")
    print(df.dtypes)
    print(f"\n  Missing Values:")
    print(df.isnull().sum())
    
    # 2. Statistical Summary
    print("\n📊 Statistical Summary:")
    print(df.describe())
    
    # Save statistical summary
    stats_df = df.describe().T
    stats_df.to_csv(f"{save_dir}/uci_statistical_summary.csv")
    print(f"  ✓ Saved statistical summary")
    
    # 3. Target Distribution
    plt.figure(figsize=(8, 6))
    target_counts = df['target'].value_counts()
    colors = ['#2ecc71', '#e74c3c']
    plt.bar(target_counts.index, target_counts.values, color=colors, alpha=0.8)
    plt.xlabel('Target', fontsize=12, fontweight='bold')
    plt.ylabel('Count', fontsize=12, fontweight='bold')
    plt.title('Target Distribution - UCI Dataset', fontsize=14, fontweight='bold')
    plt.xticks([0, 1], ['No Disease', 'Disease'])
    for i, v in enumerate(target_counts.values):
        plt.text(i, v + 5, str(v), ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/uci_target_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved target distribution plot")
    
    # 4. Correlation Matrix
    plt.figure(figsize=(14, 12))
    
    # Compute correlation
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    
    # Create heatmap
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                cmap='coolwarm', center=0, square=True, linewidths=1,
                cbar_kws={"shrink": 0.8})
    plt.title('Correlation Matrix - UCI Dataset', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/uci_correlation_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved correlation matrix")
    
    # 5. Feature Distributions
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'target' in numeric_cols:
        numeric_cols.remove('target')
    
    n_cols = 3
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
    
    for idx, col in enumerate(numeric_cols):
        ax = axes[idx]
        df[col].hist(bins=30, ax=ax, color='steelblue', alpha=0.7, edgecolor='black')
        ax.set_title(col, fontweight='bold')
        ax.set_xlabel('Value')
        ax.set_ylabel('Frequency')
        ax.grid(alpha=0.3)
    
    # Hide extra subplots
    for idx in range(len(numeric_cols), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Feature Distributions - UCI Dataset', fontsize=16, fontweight='bold', y=1.001)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/uci_feature_distributions.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved feature distributions")
    
    # 6. Age vs Target
    plt.figure(figsize=(10, 6))
    for target in sorted(df['target'].unique()):
        df[df['target'] == target]['age'].hist(
            bins=20, alpha=0.6, label=f"Target={target}", edgecolor='black'
        )
    plt.xlabel('Age', fontsize=12, fontweight='bold')
    plt.ylabel('Frequency', fontsize=12, fontweight='bold')
    plt.title('Age Distribution by Target - UCI Dataset', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/uci_age_by_target.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved age by target plot")
    
    print("\n✓ EDA Complete for UCI Dataset")


def run_uci_pipeline(data_path: str, models_dir: str, reports_dir: str) -> dict:
    """
    Run complete ML pipeline for UCI Heart Disease dataset.
    
    Args:
        data_path: Path to UCI dataset CSV.
        models_dir: Directory to save models.
        reports_dir: Directory to save reports.
        
    Returns:
        Dictionary containing all pipeline artifacts.
    """
    print_section_header("UCI HEART DISEASE PREDICTION PIPELINE")
    
    create_directory(models_dir)
    create_directory(reports_dir)
    create_directory(f"{reports_dir}/eda")
    create_directory(f"{reports_dir}/evaluation")
    
    # Load raw data for EDA
    df_raw = pd.read_csv(data_path)
    
    # Step 1: EDA
    perform_uci_eda(df_raw, f"{reports_dir}/eda")
    
    # Step 2: Preprocessing
    preprocessor = DataPreprocessor(dataset_name='uci')
    preprocessed_data = preprocessor.preprocess_pipeline(
        filepath=data_path,
        target_col='target',
        dataset_type='uci'
    )
    
    # Save preprocessing artifacts
    preprocessor.save_artifacts(models_dir)
    
    # Step 3: Model Training
    training_results = train_pipeline(
        X_train=preprocessed_data['X_train'],
        y_train=preprocessed_data['y_train'],
        X_test=preprocessed_data['X_test'],
        y_test=preprocessed_data['y_test'],
        dataset_name='uci',
        output_dir=models_dir,
        reports_dir=f"{reports_dir}/evaluation"
    )
    
    # Step 4: SHAP Explanations
    explainer = generate_shap_explanations(
        model=training_results['best_model'],
        X_train=preprocessed_data['X_train'],
        X_test=preprocessed_data['X_test'],
        feature_names=preprocessed_data['feature_columns'],
        save_dir=f"{reports_dir}/evaluation"
    )
    
    print_section_header("UCI PIPELINE COMPLETE")
    
    return {
        'preprocessor': preprocessor,
        'preprocessed_data': preprocessed_data,
        'training_results': training_results,
        'explainer': explainer
    }


if __name__ == "__main__":
    # Configuration
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(PROJECT_ROOT, "data", "uci_heart.csv")
    MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
    REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
    
    # Check if data file exists
    if not os.path.exists(DATA_PATH):
        print(f"⚠ Data file not found: {DATA_PATH}")
        print("Please place the UCI Heart Disease dataset at the specified location.")
        sys.exit(1)
    
    # Run pipeline
    results = run_uci_pipeline(DATA_PATH, MODELS_DIR, REPORTS_DIR)
    
    print("\n" + "="*80)
    print("🎉 UCI Pipeline execution completed successfully!")
    print("="*80)