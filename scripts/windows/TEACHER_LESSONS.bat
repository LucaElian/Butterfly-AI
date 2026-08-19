@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0\..\.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m butterfly teacher-lessons
set "ERR=%ERRORLEVEL%"
pause
exit /b %ERR%