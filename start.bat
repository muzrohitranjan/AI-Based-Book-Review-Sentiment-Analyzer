@echo off
title Enterprise Sentiment Analysis Platform - Setup & Launch
color 0A

echo.
echo ===============================================================
echo    🧠 ENTERPRISE SENTIMENT ANALYSIS PLATFORM v2.0
echo ===============================================================
echo    Advanced NLP • Machine Learning • Real-time Analytics
echo    Production-Ready • API Integration • Enterprise Features
echo ===============================================================
echo.

echo [1/4] 📦 Installing Enterprise Dependencies...
echo ---------------------------------------------------------------
python -m pip install --upgrade pip
python -m pip install pandas>=2.0.0 scikit-learn>=1.3.0 streamlit>=1.28.0 joblib>=1.3.0 plotly>=5.15.0 matplotlib>=3.7.0 seaborn>=0.12.0 numpy>=1.24.0 wordcloud>=1.9.0 requests>=2.31.0

if %errorlevel% neq 0 (
    echo ❌ Dependency installation failed!
    pause
    exit /b 1
)

echo ✅ Dependencies installed successfully!
echo.

echo [2/4] 🤖 Training Advanced ML Models...
echo ---------------------------------------------------------------
echo Training multiple models with hyperparameter optimization...
python train.py

if %errorlevel% neq 0 (
    echo ❌ Model training failed!
    pause
    exit /b 1
)

echo ✅ Model training completed successfully!
echo.

echo [3/4] 🔧 System Health Check...
echo ---------------------------------------------------------------
echo Verifying model files...
if exist model.pkl (
    echo ✅ Model file found
) else (
    echo ❌ Model file missing
    pause
    exit /b 1
)

if exist vectorizer.pkl (
    echo ✅ Vectorizer file found
) else (
    echo ❌ Vectorizer file missing
    pause
    exit /b 1
)

if exist model_metadata.json (
    echo ✅ Metadata file found
) else (
    echo ❌ Metadata file missing
    pause
    exit /b 1
)

echo ✅ System health check passed!
echo.

echo [4/4] 🚀 Launching Enterprise Platform...
echo ---------------------------------------------------------------
echo Starting web application on http://localhost:8501
echo.
echo 📊 Features Available:
echo    • Advanced Sentiment Analysis
echo    • Batch Processing
echo    • Real-time Analytics Dashboard
echo    • Model Performance Metrics
echo    • Research Tools
echo    • API Integration
echo.
echo Press Ctrl+C to stop the application
echo ===============================================================
echo.

python -m streamlit run app.py --server.port 8501 --server.headless false

echo.
echo Application stopped.
pause