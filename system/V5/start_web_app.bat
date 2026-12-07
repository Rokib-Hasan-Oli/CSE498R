@echo off
rem BanglaLPR V5 web app: double-click, then open http://127.0.0.1:8501 in the browser.
cd /d "%~dp0"
set PY=D:\498R\_dataset_build\venv\Scripts\python.exe
if not exist "%PY%" set PY=python
start "" http://127.0.0.1:8501
"%PY%" app\server.py --port 8501
pause
