@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Run setup.bat first.
 pause
 exit /b 1
)
echo [1] E-D2   [2] E-C
choice /c 12 /m "Choose recording"
if errorlevel 2 (
 .venv\Scripts\python.exe present.py E-C
) else (
 .venv\Scripts\python.exe present.py E-D2
)
pause
