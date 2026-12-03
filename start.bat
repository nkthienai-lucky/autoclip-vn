@echo off
setlocal
cd /d "%~dp0"
set PORT=%1
if "%PORT%"=="" set PORT=8765

if not exist ".venv\Scripts\autoclip-vn.exe" (
  echo Chua cai dat moi truong (.venv\Scripts\autoclip-vn.exe^). Hay chay install.bat truoc.
  pause
  exit /b 1
)

echo Autoclip Studio dang khoi dong...
echo Truy cap giao dien tai: http://127.0.0.1:%PORT%
start /b cmd /c "timeout /t 2 /nobreak >nul & start "" http://127.0.0.1:%PORT%"
".venv\Scripts\autoclip-vn.exe" serve --host 127.0.0.1 --port %PORT%
