@echo off
echo ============================================
echo  Ransomware Detection System - Setup
echo ============================================
echo.

cd /d "%~dp0"

echo [1/3] Installing Python dependencies...
pip install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo ERROR: Failed to install dependencies.
    pause
    exit /b 1
)

echo.
echo [2/3] Training machine learning models...
python -m ml.train
if %ERRORLEVEL% neq 0 (
    echo ERROR: Failed to train models.
    pause
    exit /b 1
)

echo.
echo [3/3] Setup complete!
echo.
echo ============================================
echo  Run "run.bat" to start the system.
echo ============================================
pause
