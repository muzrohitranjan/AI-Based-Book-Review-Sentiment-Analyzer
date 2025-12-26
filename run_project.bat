@echo off
echo Installing Python libraries...
"C:\Users\muzro\AppData\Local\Programs\Python\Python312\python.exe" -m pip install pandas scikit-learn streamlit joblib

echo Training AI model...
"C:\Users\muzro\AppData\Local\Programs\Python\Python312\python.exe" train.py

echo Starting web application...
"C:\Users\muzro\AppData\Local\Programs\Python\Python312\python.exe" -m streamlit run app.py

pause