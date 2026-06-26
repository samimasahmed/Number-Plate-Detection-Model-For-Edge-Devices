@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo Checking Python installation...
where python >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo Error: Python was not found. Please install Python 3.9 - 3.12 64-bit from python.org and add it to your PATH.
    pause
    exit /b 1
)

python -c "import sys; version = sys.version_info; sys.exit(0 if (3, 9) <= version[:2] < (3, 13) else 1)"
if %ERRORLEVEL% neq 0 (
    echo Error: Supported Python version is 3.9 to 3.12. Please check your Python version.
    pause
    exit /b 1
)

echo Creating virtual environment...
python -m venv .venv
if %ERRORLEVEL% neq 0 (
    echo Error: Failed to create virtual environment.
    pause
    exit /b 1
)

echo Activating virtual environment and installing dependencies...
call .venv\Scripts\activate.bat

python -m pip install --upgrade pip setuptools wheel
if %ERRORLEVEL% neq 0 (
    echo Warning: Failed to upgrade pip/setuptools.
)

python -m pip install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo Error: Failed to install packages from requirements.txt.
    pause
    exit /b 1
)

python verify_environment.py --skip-model
if %ERRORLEVEL% neq 0 (
    echo Warning: Environment verification script reported warnings.
)

echo.
echo ===================================================
echo Setup complete.
echo ===================================================
echo.
echo Next steps:
echo 1. Put your detector at models/plate_detector.onnx
echo 2. Put test images in data/images/
echo 3. Run:
echo    .venv\Scripts\python main.py --image samples/car.jpg
echo.
echo For benchmark:
echo    .venv\Scripts\python benchmark.py --images data/images --gt data/ground_truth.csv --threads 1
echo.
pause
