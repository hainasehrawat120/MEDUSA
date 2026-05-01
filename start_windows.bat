@echo off
REM ============================================================
REM  MEDUSA — Windows Quick Start Script
REM  Run this on your Windows PC to install and launch MEDUSA
REM ============================================================

echo.
echo   ███╗   ███╗███████╗██████╗ ██╗   ██╗███████╗ █████╗
echo   MEDUSA - Monitoring ^& Early Detection Using Secure AI
echo   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
echo   Windows Setup Script
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install from https://python.org
    pause
    exit /b 1
)
echo [OK] Python found

REM Create virtual environment
if not exist "venv" (
    echo [*] Creating virtual environment...
    python -m venv venv
)
call venv\Scripts\activate.bat
echo [OK] Virtual environment activated

REM Install dependencies
echo [*] Installing dependencies (this may take a few minutes)...
pip install --upgrade pip >nul 2>&1
pip install -r requirements.txt

REM Install spaCy model
echo [*] Downloading spaCy English model...
python -m spacy download en_core_web_sm

echo.
echo [DONE] MEDUSA setup complete!
echo.
echo   Run MEDUSA:
echo     python main.py              (interactive menu)
echo     python main.py --watch      (clipboard monitor)
echo     python main.py --test       (self-tests)
echo.
pause

REM Launch MEDUSA
python main.py
