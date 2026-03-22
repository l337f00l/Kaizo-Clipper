@echo off
REM ============================================================
REM  Kaizo Clipper — Windows Build Script
REM  Run this once to produce KaizoClipper.exe
REM  Requires: Python 3.10+ and FFmpeg on PATH
REM ============================================================

echo.
echo ╔══════════════════════════════════════╗
echo ║   Kaizo Clipper — EXE Builder        ║
echo ╚══════════════════════════════════════╝
echo.

REM Check Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.10+ from python.org
    pause
    exit /b 1
)

REM Install / upgrade required packages
echo [1/3] Installing Python dependencies...
pip install --upgrade opencv-python numpy Pillow pyinstaller

if errorlevel 1 (
    echo ERROR: Failed to install dependencies.
    pause
    exit /b 1
)

REM Build the exe
echo.
echo [2/3] Building KaizoClipper.exe (this takes 1-3 minutes)...
python -m PyInstaller kaizo_clipper.spec --clean --noconfirm

if errorlevel 1 (
    echo ERROR: PyInstaller build failed.
    pause
    exit /b 1
)

echo.
echo [3/3] Done!
echo.
echo Your exe is at:  dist\KaizoClipper.exe
echo.
echo NOTE: FFmpeg must still be installed separately and on your PATH.
echo       Download from https://ffmpeg.org/download.html
echo.
pause
