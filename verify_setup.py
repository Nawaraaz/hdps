import os
import sys
import importlib
from pathlib import Path


def check_python_version():
    """Check if Python version is 3.10 or higher."""
    version = sys.version_info
    print(f"🐍 Python Version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 10:
        print("   ✅ Python version is compatible (3.10+)")
        return True
    else:
        print("   ❌ Python 3.10+ required")
        return False


def check_required_packages():
    """Check if all required packages are installed."""
    required_packages = [
        'pandas',
        'numpy',
        'sklearn',
        'xgboost',
        'matplotlib',
        'seaborn',
        'shap',
        'streamlit',
        'joblib',
        'PIL'
    ]
    
    print("\n📦 Checking Required Packages:")
    all_installed = True
    
    for package in required_packages:
        try:
            if package == 'sklearn':
                importlib.import_module('sklearn')
            elif package == 'PIL':
                importlib.import_module('PIL')
            else:
                importlib.import_module(package)
            print(f"   ✅ {package}")
        except ImportError:
            print(f"   ❌ {package} - NOT INSTALLED")
            all_installed = False
    
    return all_installed


def check_directory_structure():
    """Check if directory structure is correct."""
    required_dirs = [
        'data',
        'src',
        'models',
        'reports',
        'reports/eda',
        'reports/evaluation'
    ]
    
    print("\n📁 Checking Directory Structure:")
    all_exist = True
    
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"   ✅ {dir_name}/")
        else:
            print(f"   ❌ {dir_name}/ - MISSING")
            all_exist = False
    
    return all_exist


def check_source_files():
    """Check if all source files exist."""
    required_files = [
        'src/utils.py',
        'src/data_preprocessing.py',
        'src/model_training.py',
        'src/explainability.py',
        'src/uci_pipeline.py',
        'src/framingham_pipeline.py',
        'app.py',
        'requirements.txt',
        'README.md'
    ]
    
    print("\n📄 Checking Source Files:")
    all_exist = True
    
    for file_name in required_files:
        if os.path.exists(file_name):
            print(f"   ✅ {file_name}")
        else:
            print(f"   ❌ {file_name} - MISSING")
            all_exist = False
    
    return all_exist


def check_datasets():
    """Check if datasets are present."""
    datasets = [
        'data/uci_heart.csv',
        'data/framingham.csv'
    ]
    
    print("\n📊 Checking Datasets:")
    datasets_exist = False
    
    for dataset in datasets:
        if os.path.exists(dataset):
            print(f"   ✅ {dataset}")
            datasets_exist = True
        else:
            print(f"   ⚠️  {dataset} - NOT FOUND")
    
    if not datasets_exist:
        print("\n   💡 Tip: Run 'python create_sample_data.py' to generate sample datasets")
    
    return datasets_exist


def check_trained_models():
    """Check if models are trained."""
    model_files = [
        'models/uci_best_model.pkl',
        'models/uci_scaler.pkl',
        'models/uci_feature_columns.pkl',
        'models/framingham_best_model.pkl',
        'models/framingham_scaler.pkl',
        'models/framingham_feature_columns.pkl'
    ]
    
    print("\n🤖 Checking Trained Models:")
    models_exist = False
    
    for model_file in model_files:
        if os.path.exists(model_file):
            print(f"   ✅ {model_file}")
            models_exist = True
        else:
            print(f"   ⚠️  {model_file} - NOT FOUND")
    
    if not models_exist:
        print("\n   💡 Tip: Train models first:")
        print("      cd src && python uci_pipeline.py")
        print("      python framingham_pipeline.py")
    
    return models_exist


def get_next_steps(datasets_exist, models_exist):
    """Provide next steps based on current state."""
    print("\n" + "="*80)
    print("📋 NEXT STEPS:")
    print("="*80)
    
    if not datasets_exist:
        print("\n1️⃣  Create datasets:")
        print("    python create_sample_data.py")
        print("\n2️⃣  Train models:")
        print("    cd src && python uci_pipeline.py")
        print("    python framingham_pipeline.py")
        print("\n3️⃣  Launch web app:")
        print("    cd .. && streamlit run app.py")
    
    elif not models_exist:
        print("\n1️⃣  Train models:")
        print("    cd src && python uci_pipeline.py")
        print("    python framingham_pipeline.py")
        print("\n2️⃣  Launch web app:")
        print("    cd .. && streamlit run app.py")
    
    else:
        print("\n✅ Everything is ready!")
        print("\n🚀 Launch the web app:")
        print("    streamlit run app.py")
        print("\nOr run the quick start script:")
        print("    ./quick_start.sh")


def main():
    """Main verification function."""
    print("="*80)
    print("HEART DISEASE PREDICTION SYSTEM - SETUP VERIFICATION".center(80))
    print("="*80)
    
    # Run all checks
    python_ok = check_python_version()
    packages_ok = check_required_packages()
    dirs_ok = check_directory_structure()
    files_ok = check_source_files()
    datasets_exist = check_datasets()
    models_exist = check_trained_models()
    
    # Summary
    print("\n" + "="*80)
    print("📊 VERIFICATION SUMMARY")
    print("="*80)
    
    checks = {
        "Python Version": python_ok,
        "Required Packages": packages_ok,
        "Directory Structure": dirs_ok,
        "Source Files": files_ok,
        "Datasets Available": datasets_exist,
        "Models Trained": models_exist
    }
    
    for check_name, status in checks.items():
        status_icon = "✅" if status else "❌"
        print(f"{status_icon} {check_name}")
    
    # Determine overall status
    critical_checks = python_ok and packages_ok and dirs_ok and files_ok
    
    if not critical_checks:
        print("\n❌ CRITICAL ISSUES DETECTED")
        print("   Please fix the issues above before proceeding.")
        return False
    
    elif not datasets_exist:
        print("\n⚠️  DATASETS NOT FOUND")
        print("   The system is set up, but datasets are missing.")
    
    elif not models_exist:
        print("\n⚠️  MODELS NOT TRAINED")
        print("   The system is set up, but models need to be trained.")
    
    else:
        print("\n✅ SYSTEM READY")
        print("   All components are properly configured!")
    
    # Provide next steps
    get_next_steps(datasets_exist, models_exist)
    
    print("\n" + "="*80)
    return critical_checks


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)