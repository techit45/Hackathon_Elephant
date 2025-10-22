@echo off
REM ============================================
REM Elephant Identification System - Setup Script
REM For Windows
REM ============================================

echo.
echo ========================================
echo   Elephant Identification System
echo   Setup Script for Windows
echo ========================================
echo.

REM Check Python installation
echo [1/5] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8 or higher from https://www.python.org/
    pause
    exit /b 1
)

python --version
echo.

REM Create virtual environment
echo [2/5] Creating virtual environment...
if not exist .venv (
    python -m venv .venv
    echo Virtual environment created successfully
) else (
    echo Virtual environment already exists
)
echo.

REM Activate virtual environment
echo [3/5] Activating virtual environment...
call .venv\Scripts\activate.bat
echo.

REM Install dependencies
echo [4/5] Installing dependencies...
echo This may take a few minutes...
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.

REM Create necessary directories
echo [5/5] Creating project directories...
if not exist models mkdir models
if not exist data\elephant_database mkdir data\elephant_database
if not exist dataset\train mkdir dataset\train
if not exist dataset\val mkdir dataset\val
echo.

REM Create .gitkeep files
echo. > models\.gitkeep
echo. > data\elephant_database\.gitkeep

echo ========================================
echo   Setup Complete!
echo ========================================
echo.
echo Next steps:
echo 1. Place your YOLO model in the 'models/' folder
echo    - Download yolov8x.pt from Ultralytics
echo    - Or it will download automatically on first run
echo.
echo 2. (Optional) Add elephant images to 'dataset/' folder
echo.
echo 3. Run the application:
echo    - Double-click run.bat
echo    - Or run: python run.py
echo.
pause
