@echo off
cd /d "%~dp0"
echo Running tests...
python -m pytest tests/ -v
if %ERRORLEVEL% neq 0 (
    echo Some tests failed.
)
pause
