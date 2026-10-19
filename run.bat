@echo off
cd /d "%~dp0"
echo ============================================
echo  Ransomware Detection System
echo  Starting...
echo ============================================
echo.
echo Dashboard URL: http://localhost:5000
echo.
echo Press Ctrl+C to stop.
echo ============================================
echo.
python app.py
pause
