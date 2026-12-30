@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Create the virtual environment as shown in README.md.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" gui.py
