@echo off
title VisionPro System Diagnostics
:: 1. Go to the project folder
cd /d "C:\Users\Santhiya M\PCB_Detector_Pro"

echo 🛠️ Step 1: Checking for App File...
if not exist app.py (
    echo ❌ ERROR: Cannot find app.py! 
    echo Current Location: %cd%
    pause
    exit
)

echo 🛠️ Step 2: Activating Virtual Environment...
call venv\Scripts\activate

echo 🛠️ Step 3: Starting VisionPro AI...
:: This 'python' command is usually where it fails if venv is broken
python app.py

echo.
echo ⚠️ The program has stopped.
pause