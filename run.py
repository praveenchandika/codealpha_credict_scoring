#!/usr/bin/env python3
"""
Advanced Credit Scoring System v3.0
Startup script with model training and evaluation
"""

import sys

def main():
    print("=" * 70)
    print("🏦 ADVANCED CREDIT SCORING SYSTEM - VERSION 3.0")
    print("=" * 70)
    print("📊 Features:")
    print("   • Multiple ML Models: Logistic Regression, Decision Trees, Random Forest, XGBoost")
    print("   • Preprocessing: Missing data handling, Feature normalization, Feature engineering")
    print("   • Evaluation Metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC")
    print("   • Comprehensive Dashboard with Model Comparison")
    print("=" * 70)

    try:
        from app import app
        print("✅ Flask app loaded successfully")
        print("🚀 Starting application at http://localhost:5000")
        print("🧪 Endpoints:")
        print("   • GET / - Main application")
        print("   • POST /predict - Single credit prediction")
        print("   • POST /train-models - Train all models")
        print("   • GET /model-metrics - Get model evaluation metrics")
        print("   • GET /health - Health check")
        print("=" * 70)
        print("⚡ Press Ctrl+C to stop")
        print()

        app.run(debug=True, host='0.0.0.0', port=5000)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
