@echo off
REM AI Dermatology - Quick Setup Script for Windows

echo.
echo ========================================
echo  AI Dermatology Setup
echo ========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org
    pause
    exit /b 1
)

echo [1/3] Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    pause
    exit /b 1
)

echo [2/3] Installing dependencies...
call venv\Scripts\activate.bat
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo ========================================
echo  Setup Complete!
echo ========================================
echo.
echo To start the backend:
echo   1. Run: venv\Scripts\activate.bat
echo   2. Run: python app.py
echo   3. Open browser: http://localhost:8000/docs (API docs)
echo.
echo To start the frontend:
echo   1. Open index.html in your browser
echo   2. Or run: python -m http.server 8080
echo      Then open: http://localhost:8080
echo.
echo Happy deploying! 🚀
echo.
pause
