@echo off
echo ============================================
echo  MNIST Digit Recognition - Setup Script
echo ============================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.8+ from https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [OK] Python is installed
echo.

REM Create virtual environment if it doesn't exist
if not exist "mnist_env" (
    echo Creating virtual environment...
    python -m venv mnist_env
    echo [OK] Virtual environment created
    echo.
) else (
    echo [INFO] Virtual environment already exists
    echo.
)

REM Activate virtual environment
echo Activating virtual environment...
call mnist_env\Scripts\activate.bat

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip --quiet

REM Install dependencies
echo Installing dependencies from requirements.txt...
pip install -r requirements.txt

echo.
echo ============================================
echo  Setup Complete!
echo ============================================
echo.
echo To activate the virtual environment manually, run:
echo   call mnist_env\Scripts\activate.bat
echo.
echo Then you can train the model with:
echo   python mnist_trainer.py
echo.
pause
