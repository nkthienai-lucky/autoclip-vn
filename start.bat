@echo off
setlocal EnableExtensions
set "HOME_DIR=%~dp0"
if "%HOME_DIR:~-1%"=="\" set "HOME_DIR=%HOME_DIR:~0,-1%"
cd /d "%HOME_DIR%"

set "PORT=%~1"
if "%PORT%"=="" set "PORT=8765"

set "AUTOCLIP_HOME=%HOME_DIR%"
set "AUTOCLIP_DATA=%HOME_DIR%\data"
set "AUTOCLIP_OUT=%HOME_DIR%\out"
set "AUTOCLIP_WORK=%HOME_DIR%\work"
set "PYTHONUTF8=1"
if exist "%HOME_DIR%\bin" set "PATH=%HOME_DIR%\bin;%PATH%"

set "PY_EXE="
if exist "%HOME_DIR%\runtime\python.exe" (
  set "PY_EXE=%HOME_DIR%\runtime\python.exe"
) else if exist "%HOME_DIR%\.venv\Scripts\python.exe" (
  set "PY_EXE=%HOME_DIR%\.venv\Scripts\python.exe"
)

if "%PY_EXE%"=="" (
  if exist "%HOME_DIR%\install.bat" (
    echo Chua co moi truong chay. Dang tu dong chay install.bat de cai dat...
    call "%HOME_DIR%\install.bat" -NoStart
    if errorlevel 1 exit /b 1
    if exist "%HOME_DIR%\.venv\Scripts\python.exe" set "PY_EXE=%HOME_DIR%\.venv\Scripts\python.exe"
  )
)

if "%PY_EXE%"=="" (
  echo Chua cai dat moi truong (.venv\Scripts\python.exe hoac runtime\python.exe^). Hay chay install.bat truoc.
  pause
  exit /b 1
)

set "URL=http://127.0.0.1:%PORT%"
set "HEALTH_URL=%URL%/api/health"

"%PY_EXE%" -c "import sys, urllib.request, webbrowser; urllib.request.urlopen(sys.argv[1], timeout=1.5); webbrowser.open(sys.argv[2])" "%HEALTH_URL%" "%URL%" >nul 2>&1
if %errorlevel%==0 (
  echo Autoclip Studio dang chay san tai: %URL%
  exit /b 0
)

echo Autoclip Studio dang khoi dong...
echo Truy cap giao dien tai: %URL%
start /b "" "%PY_EXE%" -c "import sys, time, urllib.request, webbrowser; h, u = sys.argv[1], sys.argv[2]; d = time.monotonic() + 60.0; exec('while time.monotonic() < d:\n try:\n  urllib.request.urlopen(h, timeout=1.5)\n  webbrowser.open(u)\n  break\n except Exception:\n  time.sleep(0.5)')" "%HEALTH_URL%" "%URL%"

"%PY_EXE%" -m autoclip_vn.cli serve --host 127.0.0.1 --port %PORT%
