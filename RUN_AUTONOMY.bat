@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m butterfly autonomy-loop
set "ERR=%ERRORLEVEL%"
exit /b %ERR%
