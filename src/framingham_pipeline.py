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

from imblearn.over_sampling import SMOTE


def perform_framingham_eda(df: pd.DataFrame, save_dir: str) -> None:
    """
    Perform Exploratory Data Analysis for Framingham dataset.
    """
    print_section_header("EXPLORATORY DATA ANALYSIS: FRAMINGHAM HEART STUDY")
    create_directory(save_dir)

    # Dataset overview
    print("📊 Dataset Overview:")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    print(f"\n  Data Types:\n{df.dtypes}")
    print(f"\n  Missing Values:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("  No missing values")

    # Statistical summary
    stats_df = df.describe().T
    stats_df.to_csv(f"{save_dir}/framingham_statistical_summary.csv")
    print(f"  ✓ Saved statistical summary")

    # Target distribution
    target_col = "TenYearCHD"
    target_counts = df[target_col].value_counts()
    plt.figure(figsize=(8, 6))
    colors = ["#2ecc71", "#e74c3c"]
    plt.bar(target_counts.index, target_counts.values, color=colors, alpha=0.8)
    plt.xlabel("Target", fontsize=12, fontweight="bold")
    plt.ylabel("Count", fontsize=12, fontweight="bold")
    plt.title("Target Distribution - Framingham Dataset", fontsize=14, fontweight="bold")
    plt.xticks([0, 1], ["No CHD", "CHD"])
    for i, v in enumerate(target_counts.values):
        plt.text(i, v + 50, str(v), ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/framingham_target_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved target distribution plot")
    imbalance_ratio = target_counts[0] / target_counts[1]
    print(f"  Class imbalance ratio: {imbalance_ratio:.2f}:1")

    # Correlation matrix
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    plt.figure(figsize=(16, 14))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=1,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 8},
    )
    plt.title("Correlation Matrix - Framingham Dataset", fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/framingham_correlation_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved correlation matrix")

    # Feature distributions
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    n_cols = 3
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()
    for idx, col in enumerate(numeric_cols):
        ax = axes[idx]
        df[col].hist(bins=30, ax=ax, color="steelblue", alpha=0.7, edgecolor="black")
        ax.set_title(col, fontweight="bold")
        ax.set_xlabel("Value")
        ax.set_ylabel("Frequency")
        ax.grid(alpha=0.3)
    for idx in range(len(numeric_cols), len(axes)):
        axes[idx].axis("off")
    plt.suptitle("Feature Distributions - Framingham Dataset", fontsize=16, fontweight="bold", y=1.001)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/framingham_feature_distributions.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Saved feature distributions")

    # Age vs Target
    if "age" in df.columns:
        plt.figure(figsize=(10, 6))
        for target in sorted(df[target_col].unique()):
            df[df[target_col] == target]["age"].hist(bins=20, alpha=0.6, label=f"Target={target}", edgecolor="black")
        plt.xlabel("Age", fontsize=12, fontweight="bold")
        plt.ylabel("Frequency", fontsize=12, fontweight="bold")
        plt.title("Age Distribution by Target - Framingham Dataset", fontsize=14, fontweight="bold")
        plt.legend(["No CHD", "CHD"])
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/framingham_age_by_target.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  ✓ Saved age by target plot")

    # BMI vs BP
    if "BMI" in df.columns and "sysBP" in df.columns:
        plt.figure(figsize=(10, 6))
        for target in sorted(df[target_col].unique()):
            subset = df[df[target_col] == target]
            plt.scatter(subset["BMI"], subset["sysBP"], alpha=0.5, label=f"Target={target}", s=30)
        plt.xlabel("BMI", fontsize=12, fontweight="bold")
        plt.ylabel("Systolic Blood Pressure", fontsize=12, fontweight="bold")
        plt.title("BMI vs Systolic BP - Framingham Dataset", fontsize=14, fontweight="bold")
        plt.legend(["No CHD", "CHD"])
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/framingham_bmi_vs_bp.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  ✓ Saved BMI vs BP plot")

    # Risk Factors
    risk_factors = ["currentSmoker", "prevalentStroke", "prevalentHyp", "diabetes"]
    available_factors = [f for f in risk_factors if f in df.columns]
    if available_factors:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        for idx, factor in enumerate(available_factors[:4]):
            ax = axes[idx]
            crosstab = pd.crosstab(df[factor], df[target_col], normalize="index") * 100
            crosstab.plot(kind="bar", ax=ax, color=["#2ecc71", "#e74c3c"], alpha=0.8)
            ax.set_title(f"{factor} vs CHD Risk", fontweight="bold")
            ax.set_xlabel(factor)
            ax.set_ylabel("Percentage (%)")
            ax.legend(["No CHD", "CHD"])
            ax.set_xticklabels(["No", "Yes"], rotation=0)
            ax.grid(alpha=0.3, axis="y")
        for idx in range(len(available_factors), 4):
            axes[idx].axis("off")
        plt.suptitle("Risk Factors Analysis - Framingham Dataset", fontsize=16, fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/framingham_risk_factors.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  ✓ Saved risk factors plot")

    print("\n✓ EDA Complete for Framingham Dataset")


def run_framingham_pipeline(data_path: str, models_dir: str, reports_dir: str) -> dict:
    """
    Run complete ML pipeline for Framingham Heart Study dataset.
    """
    print_section_header("FRAMINGHAM HEART STUDY PREDICTION PIPELINE")

    create_directory(models_dir)
    create_directory(reports_dir)
    create_directory(f"{reports_dir}/eda")
    create_directory(f"{reports_dir}/evaluation")

    # Load raw data for EDA
    df_raw = pd.read_csv(data_path)

    # Step 1: EDA
    perform_framingham_eda(df_raw, f"{reports_dir}/eda")

    # Step 2: Preprocessing
    preprocessor = DataPreprocessor(dataset_name="framingham")
    preprocessed_data = preprocessor.preprocess_pipeline(filepath=data_path, target_col="TenYearCHD", dataset_type="framingham")
    preprocessor.save_artifacts(models_dir)

    # Step 3: Handle class imbalance with SMOTE
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(preprocessed_data["X_train"], preprocessed_data["y_train"])

    # Step 4: Model Training
    training_results = train_pipeline(
        X_train=X_train_res,
        y_train=y_train_res,
        X_test=preprocessed_data["X_test"],
        y_test=preprocessed_data["y_test"],
        dataset_name="framingham",
        output_dir=models_dir,
        reports_dir=os.path.join(reports_dir, "evaluation")
    )

    # Step 5: SHAP explanations
    explainer = generate_shap_explanations(
        model=training_results["best_model"],
        X_train=preprocessed_data["X_train"],
        X_test=preprocessed_data["X_test"],
        feature_names=preprocessed_data["feature_columns"],
        save_dir=os.path.join(reports_dir, "evaluation")
    )

    print_section_header("FRAMINGHAM PIPELINE COMPLETE")

    return {
        "preprocessor": preprocessor,
        "preprocessed_data": preprocessed_data,
        "training_results": training_results,
        "explainer": explainer
    }


if __name__ == "__main__":
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(PROJECT_ROOT, "data", "framingham.csv")
    MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
    REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

    if not os.path.exists(DATA_PATH):
        print(f"⚠ Data file not found: {DATA_PATH}")
        sys.exit(1)

    results = run_framingham_pipeline(DATA_PATH, MODELS_DIR, REPORTS_DIR)
    print("\n" + "=" * 80)
    print("🎉 Framingham Pipeline execution completed successfully!")
    print("=" * 80)
