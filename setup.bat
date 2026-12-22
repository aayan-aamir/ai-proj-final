@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto deps
py -3.11 -m venv .venv || py -3.12 -m venv .venv || python -m venv .venv || goto error
:deps
.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu || goto error
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto error
.venv\Scripts\python.exe -m unittest -v || goto error
echo Ready. Open run-demo.bat to choose a recording.
pause
exit /b 0
:error
echo Setup failed. Check Python 3.11 or 3.12, disk space and internet access.
pause
exit /b 1
