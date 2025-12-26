import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import (
    train_test_split, cross_val_score, GridSearchCV, 
    StratifiedKFold, learning_curve, validation_curve
)
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import json
import warnings
import logging
from typing import Dict, List, Tuple, Any
import sqlite3
import hashlib

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class EnterpriseModelTrainer:
    """Enterprise-grade model training with advanced ML techniques"""
    
    def __init__(self, data_path: str = 'dataset.csv'):
        self.data_path = data_path
        self.models = {}
        self.vectorizers = {}
        self.results = {}
        self.best_model = None
        self.best_vectorizer = None
        self.training_metadata = {}
        
        # Initialize database for experiment tracking
        self.init_experiment_db()
    
    def init_experiment_db(self):
        """Initialize experiment tracking database"""
        conn = sqlite3.connect('experiments.db')
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                model_name TEXT,
                parameters TEXT,
                cv_score REAL,
                test_score REAL,
                training_time REAL,
                model_hash TEXT
            )
        """)
        
        conn.commit()
        conn.close()
    
    def log_experiment(self, model_name: str, params: Dict, cv_score: float, 
                      test_score: float, training_time: float):
        """Log experiment results"""
        conn = sqlite3.connect('experiments.db')
        cursor = conn.cursor()
        
        model_hash = hashlib.md5(str(params).encode()).hexdigest()
        
        cursor.execute("""
            INSERT INTO experiments 
            (model_name, parameters, cv_score, test_score, training_time, model_hash)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (model_name, json.dumps(params), cv_score, test_score, training_time, model_hash))
        
        conn.commit()
        conn.close()
    
    def load_and_preprocess_data(self) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Load and preprocess the dataset"""
        logger.info("Loading and preprocessing data...")
        
        # Load data
        data = pd.read_csv(self.data_path)
        logger.info(f"Dataset shape: {data.shape}")
        
        # Data quality checks
        logger.info("Performing data quality checks...")
        
        # Check for missing values
        missing_values = data.isnull().sum()
        if missing_values.any():
            logger.warning(f"Missing values found: {missing_values}")
            data = data.dropna()
        
        # Check for duplicates
        duplicates = data.duplicated().sum()
        if duplicates > 0:
            logger.warning(f"Found {duplicates} duplicate rows, removing...")
            data = data.drop_duplicates()
        
        # Text preprocessing
        data['review'] = data['review'].astype(str)
        data['review'] = data['review'].str.strip()
        
        # Remove empty reviews
        data = data[data['review'].str.len() > 0]
        
        # Class distribution
        class_dist = data['sentiment'].value_counts()
        logger.info(f"Class distribution: {class_dist.to_dict()}")
        
        # Check for class imbalance
        min_class_ratio = class_dist.min() / class_dist.max()
        if min_class_ratio < 0.5:
            logger.warning(f"Class imbalance detected. Ratio: {min_class_ratio:.2f}")
        
        X = data['review'].values
        y = data['sentiment'].values
        
        return data, X, y
    
    def create_advanced_vectorizers(self) -> Dict[str, TfidfVectorizer]:
        """Create multiple vectorizer configurations"""
        vectorizers = {
            'basic': TfidfVectorizer(
                max_features=5000,
                stop_words='english',
                lowercase=True,
                ngram_range=(1, 1)
            ),
            'bigram': TfidfVectorizer(
                max_features=10000,
                stop_words='english',
                lowercase=True,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95
            ),
            'trigram': TfidfVectorizer(
                max_features=15000,
                stop_words='english',
                lowercase=True,
                ngram_range=(1, 3),
                min_df=3,
                max_df=0.90
            ),
            'char_ngram': TfidfVectorizer(
                max_features=8000,
                analyzer='char',
                ngram_range=(3, 5),
                lowercase=True
            )
        }
        
        return vectorizers
    
    def create_model_configurations(self) -> Dict[str, Any]:
        """Create multiple model configurations"""
        models = {
            'logistic_regression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.1, 1, 10, 100],
                    'solver': ['liblinear', 'lbfgs'],
                    'penalty': ['l1', 'l2']
                }
            },
            'random_forest': {
                'model': RandomForestClassifier(random_state=42, n_jobs=-1),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
            },
            'gradient_boosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [100, 200],
                    'learning_rate': [0.05, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                }
            },
            'svm': {
                'model': SVC(random_state=42, probability=True),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['linear', 'rbf'],
                    'gamma': ['scale', 'auto']
                }
            }
        }
        
        return models
    
    def train_and_evaluate_models(self, X_train, X_test, y_train, y_test):
        """Train and evaluate multiple models with different vectorizers"""
        logger.info("Starting comprehensive model training and evaluation...")
        
        vectorizers = self.create_advanced_vectorizers()
        models = self.create_model_configurations()
        
        results = []
        
        for vec_name, vectorizer in vectorizers.items():
            logger.info(f"Training with vectorizer: {vec_name}")
            
            # Fit vectorizer and transform data
            X_train_vec = vectorizer.fit_transform(X_train)
            X_test_vec = vectorizer.transform(X_test)
            
            for model_name, model_config in models.items():
                logger.info(f"  Training model: {model_name}")
                
                start_time = datetime.now()
                
                # Grid search with cross-validation
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                
                grid_search = GridSearchCV(
                    model_config['model'],
                    model_config['params'],
                    cv=cv,
                    scoring='accuracy',
                    n_jobs=-1,
                    verbose=0
                )
                
                grid_search.fit(X_train_vec, y_train)
                
                # Best model evaluation
                best_model = grid_search.best_estimator_
                
                # Cross-validation score
                cv_scores = cross_val_score(best_model, X_train_vec, y_train, cv=cv, scoring='accuracy')
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()
                
                # Test set evaluation
                test_pred = best_model.predict(X_test_vec)
                test_accuracy = accuracy_score(y_test, test_pred)
                
                # Additional metrics
                test_pred_proba = best_model.predict_proba(X_test_vec)
                roc_auc = roc_auc_score(y_test, test_pred_proba[:, 1]) if len(np.unique(y_test)) == 2 else None
                
                training_time = (datetime.now() - start_time).total_seconds()
                
                # Store results
                result = {
                    'vectorizer': vec_name,
                    'model': model_name,
                    'best_params': grid_search.best_params_,
                    'cv_mean': cv_mean,
                    'cv_std': cv_std,
                    'test_accuracy': test_accuracy,
                    'roc_auc': roc_auc,
                    'training_time': training_time,
                    'model_object': best_model,
                    'vectorizer_object': vectorizer
                }
                
                results.append(result)
                
                # Log experiment
                self.log_experiment(
                    f"{vec_name}_{model_name}",
                    grid_search.best_params_,
                    cv_mean,
                    test_accuracy,
                    training_time
                )
                
                logger.info(f"    CV Score: {cv_mean:.4f} (±{cv_std:.4f})")
                logger.info(f"    Test Accuracy: {test_accuracy:.4f}")
                logger.info(f"    Training Time: {training_time:.2f}s")
        
        return results
    
    def select_best_model(self, results: List[Dict]) -> Tuple[Any, Any, Dict]:
        """Select the best model based on test accuracy"""
        best_result = max(results, key=lambda x: x['test_accuracy'])
        
        logger.info("Best model configuration:")
        logger.info(f"  Vectorizer: {best_result['vectorizer']}")
        logger.info(f"  Model: {best_result['model']}")
        logger.info(f"  Test Accuracy: {best_result['test_accuracy']:.4f}")
        logger.info(f"  CV Score: {best_result['cv_mean']:.4f} (±{best_result['cv_std']:.4f})")
        
        return (
            best_result['model_object'],
            best_result['vectorizer_object'],
            best_result
        )
    
    def generate_detailed_analysis(self, model, vectorizer, X_test, y_test, best_result):
        """Generate detailed model analysis"""
        logger.info("Generating detailed analysis...")
        
        # Transform test data
        X_test_vec = vectorizer.transform(X_test)
        
        # Predictions
        y_pred = model.predict(X_test_vec)
        y_pred_proba = model.predict_proba(X_test_vec)
        
        # Classification report
        class_report = classification_report(y_test, y_pred, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Feature importance (for linear models)
        feature_importance = None
        if hasattr(model, 'coef_'):
            feature_names = vectorizer.get_feature_names_out()
            coefficients = model.coef_[0]
            
            # Top positive and negative features
            top_positive_idx = np.argsort(coefficients)[-20:][::-1]
            top_negative_idx = np.argsort(coefficients)[:20]
            
            feature_importance = {
                'top_positive': [(feature_names[i], coefficients[i]) for i in top_positive_idx],
                'top_negative': [(feature_names[i], coefficients[i]) for i in top_negative_idx]
            }
        
        # ROC curve data
        roc_data = None
        if len(np.unique(y_test)) == 2:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1], pos_label='positive')
            roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
            roc_data = {'fpr': fpr.tolist(), 'tpr': tpr.tolist(), 'auc': roc_auc}
        
        analysis = {
            'classification_report': class_report,
            'confusion_matrix': cm.tolist(),
            'feature_importance': feature_importance,
            'roc_data': roc_data,
            'model_config': best_result
        }
        
        return analysis
    
    def save_models_and_metadata(self, model, vectorizer, analysis, results):
        """Save models and comprehensive metadata"""
        logger.info("Saving models and metadata...")
        
        # Save model and vectorizer
        joblib.dump(model, 'model.pkl')
        joblib.dump(vectorizer, 'vectorizer.pkl')
        
        # Prepare metadata
        metadata = {
            'training_timestamp': datetime.now().isoformat(),
            'best_model': analysis['model_config'],
            'all_results': results,
            'analysis': {
                'classification_report': analysis['classification_report'],
                'confusion_matrix': analysis['confusion_matrix'],
                'roc_data': analysis['roc_data']
            },
            'feature_importance': analysis['feature_importance'],
            'model_version': '2.0',
            'framework_versions': {
                'sklearn': '1.3.0',
                'pandas': pd.__version__,
                'numpy': np.__version__
            }
        }
        
        # Save metadata
        with open('model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        # Save feature importance separately for easy access
        if analysis['feature_importance']:
            with open('feature_importance.json', 'w') as f:
                json.dump(analysis['feature_importance'], f, indent=2)
        
        logger.info("Models and metadata saved successfully!")
    
    def create_visualizations(self, results: List[Dict], analysis: Dict):
        """Create comprehensive visualizations"""
        logger.info("Creating visualizations...")
        
        # Model comparison
        results_df = pd.DataFrame([
            {
                'Model': f"{r['vectorizer']}_{r['model']}",
                'CV_Score': r['cv_mean'],
                'Test_Accuracy': r['test_accuracy'],
                'Training_Time': r['training_time']
            }
            for r in results
        ])
        
        # Save results
        results_df.to_csv('model_comparison.csv', index=False)
        
        # Create plots using matplotlib for saving
        plt.style.use('seaborn-v0_8')
        
        # Model comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Accuracy comparison
        results_df.plot(x='Model', y='Test_Accuracy', kind='bar', ax=axes[0,0], rot=45)
        axes[0,0].set_title('Test Accuracy Comparison')
        axes[0,0].set_ylabel('Accuracy')
        
        # Training time comparison
        results_df.plot(x='Model', y='Training_Time', kind='bar', ax=axes[0,1], rot=45, color='orange')
        axes[0,1].set_title('Training Time Comparison')
        axes[0,1].set_ylabel('Time (seconds)')
        
        # Confusion matrix
        cm = np.array(analysis['confusion_matrix'])
        sns.heatmap(cm, annot=True, fmt='d', ax=axes[1,0], cmap='Blues')
        axes[1,0].set_title('Confusion Matrix')
        axes[1,0].set_xlabel('Predicted')
        axes[1,0].set_ylabel('Actual')
        
        # ROC curve
        if analysis['roc_data']:
            roc_data = analysis['roc_data']
            axes[1,1].plot(roc_data['fpr'], roc_data['tpr'], 
                          label=f'ROC Curve (AUC = {roc_data["auc"]:.3f})')
            axes[1,1].plot([0, 1], [0, 1], 'k--', label='Random')
            axes[1,1].set_xlabel('False Positive Rate')
            axes[1,1].set_ylabel('True Positive Rate')
            axes[1,1].set_title('ROC Curve')
            axes[1,1].legend()
        
        plt.tight_layout()
        plt.savefig('model_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("Visualizations saved as 'model_analysis.png'")
    
    def run_comprehensive_training(self):
        """Run the complete training pipeline"""
        logger.info("🚀 Starting Enterprise Model Training Pipeline")
        logger.info("=" * 60)
        
        start_time = datetime.now()
        
        try:
            # Load and preprocess data
            data, X, y = self.load_and_preprocess_data()
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            logger.info(f"Training samples: {len(X_train)}")
            logger.info(f"Testing samples: {len(X_test)}")
            
            # Train and evaluate models
            results = self.train_and_evaluate_models(X_train, X_test, y_train, y_test)
            
            # Select best model
            best_model, best_vectorizer, best_result = self.select_best_model(results)
            
            # Generate detailed analysis
            analysis = self.generate_detailed_analysis(
                best_model, best_vectorizer, X_test, y_test, best_result
            )
            
            # Save models and metadata
            self.save_models_and_metadata(best_model, best_vectorizer, analysis, results)
            
            # Create visualizations
            self.create_visualizations(results, analysis)
            
            total_time = (datetime.now() - start_time).total_seconds()
            
            logger.info("=" * 60)
            logger.info("🎉 Training Pipeline Completed Successfully!")
            logger.info(f"Total Training Time: {total_time:.2f} seconds")
            logger.info(f"Best Model: {best_result['vectorizer']}_{best_result['model']}")
            logger.info(f"Best Test Accuracy: {best_result['test_accuracy']:.4f}")
            logger.info("=" * 60)
            
            # Test with sample predictions
            self.test_sample_predictions(best_model, best_vectorizer)
            
        except Exception as e:
            logger.error(f"Training pipeline failed: {str(e)}")
            raise
    
    def test_sample_predictions(self, model, vectorizer):
        """Test the model with sample predictions"""
        logger.info("🧪 Testing with sample predictions:")
        
        test_samples = [
            "This book is absolutely fantastic and well-written!",
            "Terrible book, complete waste of time and money.",
            "The story was okay, nothing special but readable.",
            "Outstanding character development and brilliant plot!",
            "Boring and predictable, couldn't finish it.",
            "A masterpiece of modern literature, highly recommended!"
        ]
        
        for sample in test_samples:
            vec_sample = vectorizer.transform([sample])
            prediction = model.predict(vec_sample)[0]
            confidence = model.predict_proba(vec_sample)[0].max()
            
            logger.info(f"'{sample[:50]}...' -> {prediction.upper()} ({confidence:.2%})")

if __name__ == "__main__":
    # Initialize and run training
    trainer = EnterpriseModelTrainer()
    trainer.run_comprehensive_training()
    
    print("\n🎉 Enterprise Model Training Complete!")
    print("📁 Generated Files:")
    print("   - model.pkl (best trained model)")
    print("   - vectorizer.pkl (best vectorizer)")
    print("   - model_metadata.json (comprehensive metadata)")
    print("   - feature_importance.json (feature analysis)")
    print("   - model_comparison.csv (all model results)")
    print("   - model_analysis.png (visualizations)")
    print("   - experiments.db (experiment tracking)")
    print("   - training.log (detailed logs)")
    print("\n🚀 Ready to run: streamlit run app.py")