@echo off
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
if errorlevel 1 (
  echo.
  echo Cai dat gap loi. Nhan phim bat ky de dong...
  pause >nul
  exit /b 1
)
