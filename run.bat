@echo off
REM ============================================
REM Elephant Identification System - Run Script
REM For Windows
REM ============================================

echo.
echo ========================================
echo   Elephant Identification System
echo ========================================
echo.

REM Check if virtual environment exists
if not exist .venv (
    echo ERROR: Virtual environment not found!
    echo Please run setup.bat first
    pause
    exit /b 1
)

REM Activate virtual environment
call .venv\Scripts\activate.bat

REM Run the application
echo Starting Elephant Identification System...
echo.
python run.py

REM If error occurs
if errorlevel 1 (
    echo.
    echo ========================================
    echo   An error occurred!
    echo ========================================
    echo.
    echo Please check:
    echo 1. Dependencies are installed (run setup.bat)
    echo 2. Python version is 3.8 or higher
    echo 3. YOLO model exists in models/ folder
    echo.
    pause
)
