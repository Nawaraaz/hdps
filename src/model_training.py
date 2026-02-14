import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)
import xgboost as xgb
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

from utils import (
    save_pickle, 
    save_json, 
    print_section_header,
    convert_numpy_types,
    format_metrics_report
)


class ModelTrainer:
    """
    A class for training and evaluating machine learning models
    for heart disease prediction.
    """
    
    def __init__(self, dataset_name: str):
        """
        Initialize the model trainer.
        
        Args:
            dataset_name: Name of the dataset ('uci' or 'framingham').
        """
        self.dataset_name = dataset_name
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.evaluation_results = {}
        
    def get_model_configs(self) -> Dict[str, Dict]:
        """
        Get model configurations with hyperparameter grids.
        
        Returns:
            Dictionary of model configurations.
        """
        configs = {
            'Logistic Regression': {
                'model': LogisticRegression(max_iter=1000, random_state=42),
                'params': {
                    'C': [0.01, 0.1, 1, 10],
                    'penalty': ['l2'],
                    'solver': ['lbfgs', 'liblinear']
                }
            },
            'Random Forest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 20, 30, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
            },
            'XGBoost': {
                'model': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1, 0.3],
                    'subsample': [0.8, 1.0],
                    'colsample_bytree': [0.8, 1.0]
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1, 0.3],
                    'subsample': [0.8, 1.0]
                }
            }
        }
        return configs
    
    def train_model_with_tuning(self, model_name: str, model, param_grid: Dict,
                               X_train: np.ndarray, y_train: np.ndarray,
                               cv: int = 5) -> Tuple[Any, Dict]:
        """
        Train a model with hyperparameter tuning using GridSearchCV.
        
        Args:
            model_name: Name of the model.
            model: Model instance.
            param_grid: Hyperparameter grid for tuning.
            X_train: Training features.
            y_train: Training labels.
            cv: Number of cross-validation folds.
            
        Returns:
            Tuple of (best_model, best_params).
        """
        print(f"\n🔄 Training {model_name}...")
        
        # For faster training, use fewer param combinations for some models
        if model_name in ['Random Forest', 'XGBoost', 'Gradient Boosting']:
            # Reduce grid for faster execution
            if 'n_estimators' in param_grid:
                param_grid['n_estimators'] = [100, 200]
            if 'max_depth' in param_grid:
                param_grid['max_depth'] = param_grid['max_depth'][:2]
        
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=cv,
            scoring='f1',
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"  ✓ Best parameters: {grid_search.best_params_}")
        print(f"  ✓ Best CV F1 Score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_, grid_search.best_params_
    
    def evaluate_model(self, model, X_test: np.ndarray, y_test: np.ndarray,
                      model_name: str) -> Dict[str, float]:
        """
        Evaluate a trained model on test data.
        
        Args:
            model: Trained model.
            X_test: Test features.
            y_test: Test labels.
            model_name: Name of the model.
            
        Returns:
            Dictionary of evaluation metrics.
        """
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'model_name': model_name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        return metrics
    
    def plot_confusion_matrix(self, y_test: np.ndarray, y_pred: np.ndarray,
                             model_name: str, save_path: str) -> None:
        """
        Plot and save confusion matrix.
        
        Args:
            y_test: True labels.
            y_pred: Predicted labels.
            model_name: Name of the model.
            save_path: Path to save the plot.
        """
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Disease', 'Disease'],
                   yticklabels=['No Disease', 'Disease'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved confusion matrix: {save_path}")
    
    def plot_roc_curve(self, y_test: np.ndarray, y_pred_proba: np.ndarray,
                      model_name: str, save_path: str) -> None:
        """
        Plot and save ROC curve.
        
        Args:
            y_test: True labels.
            y_pred_proba: Predicted probabilities.
            model_name: Name of the model.
            save_path: Path to save the plot.
        """
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.3f})', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved ROC curve: {save_path}")
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray,
                        reports_dir: str) -> Dict[str, Dict]:
        """
        Train all models and evaluate them.
        
        Args:
            X_train: Training features.
            y_train: Training labels.
            X_test: Test features.
            y_test: Test labels.
            reports_dir: Directory to save evaluation reports.
            
        Returns:
            Dictionary of all model results.
        """
        print_section_header("TRAINING ALL MODELS")
        
        configs = self.get_model_configs()
        results = {}
        
        for model_name, config in configs.items():
            # Train with hyperparameter tuning
            best_model, best_params = self.train_model_with_tuning(
                model_name=model_name,
                model=config['model'],
                param_grid=config['params'],
                X_train=X_train,
                y_train=y_train
            )
            
            # Evaluate
            metrics = self.evaluate_model(best_model, X_test, y_test, model_name)
            
            # Store results
            results[model_name] = {
                'model': best_model,
                'params': best_params,
                'metrics': metrics
            }
            
            self.models[model_name] = best_model
            
            # Print metrics
            print(format_metrics_report(metrics, f"{model_name} Results"))
            
            # Generate visualizations
            y_pred = best_model.predict(X_test)
            y_pred_proba = best_model.predict_proba(X_test)[:, 1]
            
            # Confusion Matrix
            cm_path = f"{reports_dir}/confusion_matrix_{self.dataset_name}_{model_name.replace(' ', '_')}.png"
            self.plot_confusion_matrix(y_test, y_pred, model_name, cm_path)
            
            # ROC Curve
            roc_path = f"{reports_dir}/roc_curve_{self.dataset_name}_{model_name.replace(' ', '_')}.png"
            self.plot_roc_curve(y_test, y_pred_proba, model_name, roc_path)
        
        self.evaluation_results = results
        return results
    
    def select_best_model(self, results: Dict[str, Dict],
                         metric: str = 'f1_score') -> Tuple[Any, str, Dict]:
        """
        Select the best performing model based on a metric.
        
        Args:
            results: Dictionary of model results.
            metric: Metric to use for selection (default: 'f1_score').
            
        Returns:
            Tuple of (best_model, model_name, metrics).
        """
        print_section_header("SELECTING BEST MODEL")
        
        best_score = -1
        best_name = None
        
        print(f"Comparing models based on {metric}:\n")
        for model_name, result in results.items():
            score = result['metrics'][metric]
            print(f"  {model_name:.<30} {score:.4f}")
            
            if score > best_score:
                best_score = score
                best_name = model_name
        
        self.best_model = results[best_name]['model']
        self.best_model_name = best_name
        
        print(f"\n🏆 Best Model: {best_name}")
        print(f"   {metric}: {best_score:.4f}")
        
        return self.best_model, best_name, results[best_name]['metrics']
    
    def save_best_model(self, output_dir: str) -> None:
        """
        Save the best model and its metadata.
        
        Args:
            output_dir: Directory to save the model.
        """
        print_section_header("SAVING BEST MODEL")
        
        if self.best_model is None:
            print("⚠ No best model selected. Please run select_best_model() first.")
            return
        
        # Save model
        model_path = f"{output_dir}/{self.dataset_name}_best_model.pkl"
        save_pickle(self.best_model, model_path)
        
        # Save metadata
        metadata = {
            'dataset_name': self.dataset_name,
            'model_name': self.best_model_name,
            'model_type': type(self.best_model).__name__,
            'metrics': convert_numpy_types(
                self.evaluation_results[self.best_model_name]['metrics']
            ),
            'best_params': convert_numpy_types(
                self.evaluation_results[self.best_model_name]['params']
            )
        }
        
        metadata_path = f"{output_dir}/{self.dataset_name}_model_metadata.json"
        save_json(metadata, metadata_path)
        
        print("✓ Best model and metadata saved successfully")
    
    def generate_comparison_plot(self, results: Dict[str, Dict],
                                save_path: str) -> None:
        """
        Generate a comparison plot of all models.
        
        Args:
            results: Dictionary of model results.
            save_path: Path to save the plot.
        """
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        # Prepare data
        models = list(results.keys())
        data = {metric: [] for metric in metrics_to_plot}
        
        for model_name in models:
            for metric in metrics_to_plot:
                data[metric].append(results[model_name]['metrics'][metric])
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(models))
        width = 0.15
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        for i, (metric, values) in enumerate(data.items()):
            offset = width * (i - 2)
            ax.bar(x + offset, values, width, label=metric.replace('_', ' ').title(),
                  color=colors[i])
        
        ax.set_xlabel('Models', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title(f'Model Performance Comparison - {self.dataset_name.upper()}',
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend(loc='lower right')
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved comparison plot: {save_path}")


def train_pipeline(X_train: np.ndarray, y_train: np.ndarray,
                  X_test: np.ndarray, y_test: np.ndarray,
                  dataset_name: str, output_dir: str,
                  reports_dir: str) -> Dict:
    """
    Complete training pipeline from model training to saving.
    
    Args:
        X_train: Training features.
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.
        dataset_name: Name of the dataset.
        output_dir: Directory to save models.
        reports_dir: Directory to save reports.
        
    Returns:
        Dictionary containing training results.
    """
    print_section_header(f"TRAINING PIPELINE: {dataset_name.upper()}")
    
    # Initialize trainer
    trainer = ModelTrainer(dataset_name)
    
    # Train all models
    results = trainer.train_all_models(X_train, y_train, X_test, y_test, reports_dir)
    
    # Select best model
    best_model, best_name, best_metrics = trainer.select_best_model(results)
    
    # Save best model
    trainer.save_best_model(output_dir)
    
    # Generate comparison plot
    comparison_path = f"{reports_dir}/model_comparison_{dataset_name}.png"
    trainer.generate_comparison_plot(results, comparison_path)
    
    print_section_header("TRAINING PIPELINE COMPLETE")
    
    return {
        'trainer': trainer,
        'results': results,
        'best_model': best_model,
        'best_name': best_name,
        'best_metrics': best_metrics
    }


if __name__ == "__main__":
    print("Model Training Module")
    print("This module is meant to be imported, not run directly.")