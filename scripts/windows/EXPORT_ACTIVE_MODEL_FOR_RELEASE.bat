@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0\..\.."

echo ========================================
echo  ButterflyAI - EXPORT ACTIVE MODEL
echo ========================================
echo.
echo Exporta dinamicamente el cerebro ACTIVE registrado.
echo Incluye solo pesos de inferencia, metadata, tokenizer y hashes.
echo.

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m butterfly export-release
if errorlevel 1 goto fail
pause
exit /b 0

:fail
echo.
echo ERROR exportando el cerebro ACTIVE.
echo Ejecuta scripts\windows\STATUS.bat y scripts\windows\STORAGE_STATUS.bat para revisar el estado actual.
pause
exit /b 1