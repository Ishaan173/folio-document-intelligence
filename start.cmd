@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" run.py %*
) else (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python was not found. Read README.md for prerequisites.
    pause
    exit /b 1
  )
  python run.py %*
)
if errorlevel 1 pause
