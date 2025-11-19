
from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
    xgboost_available = True
except ImportError:
    xgboost_available = False
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import warnings
import logging
import traceback

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

class AdvancedCreditScoringModel:
    """Advanced Credit Scoring with Multiple ML Models and Comprehensive Evaluation"""

    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        self.feature_cols = None
        self.best_model = None
        self.best_model_name = None
        self.model_metrics = {}
        logger.info("Advanced Credit Scoring Model initialized")

    def create_synthetic_training_data(self, n_samples=1000):
        """Create realistic synthetic credit data for model training"""
        np.random.seed(42)

        # Generate features
        age = np.clip(np.random.normal(40, 12, n_samples), 18, 75).astype(int)
        income = np.clip(np.random.normal(500000, 200000, n_samples), 100000, 5000000)
        debt = np.clip(np.random.normal(200000, 150000, n_samples), 0, 2000000)
        credit_history = np.clip(np.random.normal(8, 4, n_samples), 0, 30)
        payment_history = np.clip(np.random.normal(720, 80, n_samples), 300, 850)
        employment_years = np.clip(np.random.normal(5, 3, n_samples), 0, 40)
        employment_status = np.random.choice([0, 1, 2], n_samples, p=[0.7, 0.2, 0.1])
        credit_accounts = np.clip(np.random.poisson(4, n_samples), 1, 15)
        credit_utilization = np.random.uniform(0, 100, n_samples)
        loan_amount = np.clip(np.random.normal(300000, 200000, n_samples), 50000, 2000000)

        # Create target variable based on financial indicators
        default_probability = (
            0.5 +
            (income < 300000) * 0.3 +
            (debt / income > 0.5) * 0.3 +
            (payment_history < 650) * 0.4 +
            (credit_utilization > 70) * 0.2 +
            (employment_status == 2) * 0.3 -
            (credit_history > 10) * 0.2 -
            (payment_history > 750) * 0.2
        )
        default_probability = np.clip(default_probability, 0, 1)
        default = (np.random.random(n_samples) < default_probability).astype(int)

        data = pd.DataFrame({
            'age': age,
            'income': income,
            'debt': debt,
            'credit_history': credit_history,
            'payment_history': payment_history,
            'employment_years': employment_years,
            'employment_status': employment_status,
            'credit_accounts': credit_accounts,
            'credit_utilization': credit_utilization,
            'loan_amount': loan_amount,
            'default': default
        })

        return data

    def preprocess_data(self, df):
        """Comprehensive preprocessing: handle missing data, normalize"""
        logger.info("Starting data preprocessing")

        # Handle missing data
        df = df.fillna(df.mean(numeric_only=True))

        # Feature engineering
        df['debt_to_income_ratio'] = df['debt'] / (df['income'] + 1e-6)
        df['loan_to_income_ratio'] = df['loan_amount'] / (df['income'] + 1e-6)
        df['age_employment_ratio'] = df['employment_years'] / (df['age'] + 1e-6)

        # Identify numeric and categorical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols.remove('default') if 'default' in numeric_cols else None

        # Normalize numeric features
        scaler = StandardScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

        self.feature_cols = numeric_cols
        self.scalers['main'] = scaler

        logger.info(f"Preprocessing complete. Features: {len(numeric_cols)}")
        return df

    def train_models(self, df):
        """Train multiple ML models and evaluate each"""
        logger.info("Starting model training")

        # Preprocess data
        df_processed = self.preprocess_data(df.copy())

        X = df_processed[self.feature_cols]
        y = df_processed['default']

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Define models
        models_to_train = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(max_depth=10, min_samples_split=20, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        }

        if xgboost_available:
            models_to_train['XGBoost'] = XGBClassifier(n_estimators=100, max_depth=6, random_state=42, verbosity=0)

        # Train and evaluate each model
        for model_name, model in models_to_train.items():
            logger.info(f"Training {model_name}...")
            model.fit(X_train, y_train)

            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]

            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1_score': f1_score(y_test, y_pred, zero_division=0),
                'roc_auc': roc_auc_score(y_test, y_pred_proba),
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                'classification_report': classification_report(y_test, y_pred, zero_division=0)
            }

            self.models[model_name] = model
            self.model_metrics[model_name] = metrics

            logger.info(f"{model_name} - Accuracy: {metrics['accuracy']:.3f}, ROC-AUC: {metrics['roc_auc']:.3f}")

        # Select best model based on ROC-AUC
        best_roc_auc = 0
        for model_name, metrics in self.model_metrics.items():
            if metrics['roc_auc'] > best_roc_auc:
                best_roc_auc = metrics['roc_auc']
                self.best_model_name = model_name
                self.best_model = self.models[model_name]

        logger.info(f"Best model: {self.best_model_name} with ROC-AUC: {best_roc_auc:.3f}")

    def predict(self, applicant_data):
        """Predict creditworthiness for new applicant"""
        if self.best_model is None:
            # Train models if not already trained
            training_data = self.create_synthetic_training_data(1000)
            self.train_models(training_data)

        # Prepare data
        df_applicant = pd.DataFrame([applicant_data])

        # Calculate ratios
        df_applicant['debt_to_income_ratio'] = df_applicant['debt'] / (df_applicant['income'] + 1e-6)
        df_applicant['loan_to_income_ratio'] = df_applicant['loan_amount'] / (df_applicant['income'] + 1e-6)
        df_applicant['age_employment_ratio'] = df_applicant['employment_years'] / (df_applicant['age'] + 1e-6)

        # Normalize
        X = df_applicant[self.feature_cols]
        X_scaled = self.scalers['main'].transform(X)

        # Predict
        prediction = self.best_model.predict(X_scaled)[0]
        probability = self.best_model.predict_proba(X_scaled)[0, 1]

        return prediction, probability

# Initialize model
credit_model = AdvancedCreditScoringModel()

@app.route('/')
def index():
    """Serve main application page"""
    logger.info("Main page requested")
    return render_template('index.html')

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model': 'advanced_v3',
        'models_available': list(credit_model.models.keys()),
        'best_model': credit_model.best_model_name,
        'version': '3.0-Advanced'
    })

@app.route('/train-models', methods=['POST'])
def train_models_endpoint():
    """Train all models endpoint"""
    try:
        logger.info("Training models...")
        training_data = credit_model.create_synthetic_training_data(1000)
        credit_model.train_models(training_data)

        metrics_summary = {}
        for model_name, metrics in credit_model.model_metrics.items():
            metrics_summary[model_name] = {
                'accuracy': round(metrics['accuracy'], 4),
                'precision': round(metrics['precision'], 4),
                'recall': round(metrics['recall'], 4),
                'f1_score': round(metrics['f1_score'], 4),
                'roc_auc': round(metrics['roc_auc'], 4)
            }

        return jsonify({
            'success': True,
            'message': 'Models trained successfully',
            'best_model': credit_model.best_model_name,
            'metrics': metrics_summary
        })
    except Exception as e:
        logger.error(f"Error training models: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Credit prediction endpoint"""
    try:
        data = request.get_json()

        # Prepare applicant data
        applicant_data = {
            'age': int(float(data['age'])),
            'income': float(data['annual_income']),
            'debt': float(data.get('debt', 100000)),
            'credit_history': int(float(data['credit_history_length'])),
            'payment_history': int(float(data['payment_history_score'])),
            'employment_years': int(float(data['employment_length'])),
            'employment_status': int(data['employment_status'] == 'Unemployed'),
            'credit_accounts': int(float(data['num_credit_accounts'])),
            'credit_utilization': float(data['credit_utilization']),
            'loan_amount': float(data['loan_amount'])
        }

        # Make prediction
        prediction, probability = credit_model.predict(applicant_data)

        # Determine decision
        if probability > 0.7:
            decision = 'REJECT'
            risk_level = 'HIGH'
            risk_color = '#dc3545'
            recommendation = 'Application REJECTED - High default risk detected'
        elif probability > 0.4:
            decision = 'MANUAL REVIEW'
            risk_level = 'MEDIUM'
            risk_color = '#ffc107'
            recommendation = 'Application requires manual review'
        else:
            decision = 'APPROVE'
            risk_level = 'LOW'
            risk_color = '#28a745'
            recommendation = 'Application APPROVED - Low default risk'

        # Model evaluation info
        best_metrics = credit_model.model_metrics.get(credit_model.best_model_name, {})

        response = {
            'success': True,
            'prediction': int(prediction),
            'probability': round(probability * 100, 2),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'decision': decision,
            'recommendation': recommendation,
            'best_model': credit_model.best_model_name,
            'model_accuracy': round(best_metrics.get('accuracy', 0), 4),
            'model_precision': round(best_metrics.get('precision', 0), 4),
            'model_recall': round(best_metrics.get('recall', 0), 4),
            'model_f1': round(best_metrics.get('f1_score', 0), 4),
            'model_roc_auc': round(best_metrics.get('roc_auc', 0), 4)
        }

        return jsonify(response)
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/model-metrics', methods=['GET'])
def get_model_metrics():
    """Get all model metrics"""
    try:
        metrics_summary = {}
        for model_name, metrics in credit_model.model_metrics.items():
            metrics_summary[model_name] = {
                'accuracy': round(metrics['accuracy'], 4),
                'precision': round(metrics['precision'], 4),
                'recall': round(metrics['recall'], 4),
                'f1_score': round(metrics['f1_score'], 4),
                'roc_auc': round(metrics['roc_auc'], 4)
            }

        return jsonify({
            'success': True,
            'metrics': metrics_summary,
            'best_model': credit_model.best_model_name
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    print("=" * 60)
    print("🏦 ADVANCED CREDIT SCORING SYSTEM v3.0")
    print("💰 Features: Logistic Regression, Decision Trees, Random Forest, XGBoost")
    print("📊 Evaluation Metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)
