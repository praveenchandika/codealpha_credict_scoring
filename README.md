# Advanced Credit Scoring System v3.0

## 🎯 Comprehensive Credit Risk Assessment with Multiple ML Models

### ✨ Key Features

#### 🤖 Machine Learning Models
- **Logistic Regression** - Fast, interpretable baseline model
- **Decision Trees** - Rule-based hierarchical classification
- **Random Forest** - Ensemble method for robust predictions
- **XGBoost** - Gradient boosting for superior accuracy

#### 📊 Evaluation Metrics
- **Accuracy** - Overall prediction correctness (%)
- **Precision** - True positives out of predicted positives
- **Recall** - True positives out of actual positives
- **F1-Score** - Harmonic mean of precision and recall
- **ROC-AUC** - Area under the ROC curve (0.5-1.0)

#### 🔧 Data Preprocessing
- **Missing Data Handling** - Automatic imputation with mean values
- **Feature Normalization** - StandardScaler for consistent scale
- **Feature Engineering** - Derived features (debt-to-income ratio, etc.)

#### 📋 Credit Features
- Age, Annual Income, Debt
- Credit History Length, Payment History (CIBIL Score)
- Employment Years, Employment Status
- Number of Credit Accounts, Credit Utilization
- Requested Loan Amount

### 🚀 Quick Start

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Application:**
   ```bash
   python run.py
   ```

3. **Access Web Interface:**
   - Open: `http://localhost:5000`
   - Three tabs available:
     - **Credit Prediction** - Single applicant risk assessment
     - **Model Metrics** - Compare all 4 ML models
     - **Train Models** - Re-train models with new data

### 📖 Usage

#### Predict Credit Risk
1. Go to "Credit Prediction" tab
2. Fill in applicant details
3. Click "Predict Credit Risk"
4. View:
   - Approval/Rejection decision
   - Default probability
   - Model performance metrics

#### View Model Metrics
1. Go to "Model Metrics" tab
2. Compare performance across:
   - Logistic Regression
   - Decision Trees
   - Random Forest
   - XGBoost
3. Best model indicated by highest ROC-AUC

#### Train New Models
1. Go to "Train Models" tab
2. Click "Train All Models"
3. System trains on 1000 synthetic credit samples
4. View updated metrics after training
5. Best model automatically selected

### 🎓 Model Performance

Each model is evaluated on test data (20% of training set) using:
- **Accuracy**: Measures overall correctness
- **Precision**: Important for minimizing false positives (rejecting good applicants)
- **Recall**: Important for minimizing false negatives (approving bad applicants)
- **F1-Score**: Balance between precision and recall
- **ROC-AUC**: Overall discriminative ability

### 📊 API Endpoints

#### GET /
Main application interface

#### POST /predict
Single credit prediction
```json
Request: {
  "age": 28,
  "annual_income": 600000,
  "credit_history_length": 5,
  "payment_history_score": 720,
  "employment_length": 3,
  "employment_status": "Employed",
  "credit_utilization": 25,
  "num_credit_accounts": 3,
  "loan_amount": 250000
}

Response: {
  "success": true,
  "decision": "APPROVE",
  "probability": 15.5,
  "best_model": "Random Forest",
  "model_accuracy": 0.85,
  "model_roc_auc": 0.92
}
```

#### POST /train-models
Train all models with synthetic data

#### GET /model-metrics
Get all trained models' evaluation metrics

#### GET /health
Health check endpoint

### 🔍 Decision Logic

- **0-35% Default Probability**: APPROVE (Low Risk)
- **35-70% Default Probability**: MANUAL REVIEW (Medium Risk)
- **70-100% Default Probability**: REJECT (High Risk)

### 📱 Technical Stack
- **Backend**: Flask (Python)
- **Frontend**: HTML5, CSS3, JavaScript
- **ML Libraries**: scikit-learn, XGBoost, pandas, numpy
- **Database**: In-memory (synthetic for demo)

### 🛠️ Customization

Modify `app.py` to:
- Change model hyperparameters
- Adjust decision thresholds
- Add new features
- Use real datasets instead of synthetic

### 📈 Model Selection

The system automatically selects the best model based on ROC-AUC:
- Trains all 4 models on same data
- Evaluates on test set
- Selects model with highest ROC-AUC
- Uses best model for predictions

### ✅ Validation

All inputs are validated:
- Age: 18-80 years
- Income: ₹100K - ₹5Cr
- CIBIL Score: 300-850
- Credit Utilization: 0-100%
- All numeric fields checked for range

---

**Advanced Credit Scoring System v3.0**  
🚀 Multiple ML Models | 📊 Comprehensive Metrics | ✨ Production-Ready
