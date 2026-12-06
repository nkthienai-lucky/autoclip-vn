@echo off
setlocal EnableExtensions
set "HOME_DIR=%~dp0"
if "%HOME_DIR:~-1%"=="\" set "HOME_DIR=%HOME_DIR:~0,-1%"
cd /d "%HOME_DIR%"

set "PORT=%~1"
if "%PORT%"=="" if not "%AUTOCLIP_PORT%"=="" set "PORT=%AUTOCLIP_PORT%"
if "%PORT%"=="" set "PORT=8765"

set "AUTOCLIP_HOME=%HOME_DIR%"
if "%AUTOCLIP_DATA%"=="" set "AUTOCLIP_DATA=%HOME_DIR%\data"
if "%AUTOCLIP_OUT%"=="" set "AUTOCLIP_OUT=%HOME_DIR%\out"
if "%AUTOCLIP_WORK%"=="" set "AUTOCLIP_WORK=%HOME_DIR%\work"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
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

"%PY_EXE%" -m autoclip_vn.platform_compat --open-if-running "%HEALTH_URL%" "%URL%" >nul 2>&1
if %errorlevel%==0 (
  echo Autoclip Studio dang chay san tai: %URL%
  exit /b 0
)

echo Autoclip Studio dang khoi dong...
echo Truy cap giao dien tai: %URL%
start /b "" "%PY_EXE%" -m autoclip_vn.platform_compat --wait-open "%HEALTH_URL%" "%URL%"

"%PY_EXE%" -m autoclip_vn.cli serve --host 127.0.0.1 --port %PORT%
if errorlevel 1 (
  echo.
  echo Studio da dung voi ma loi %errorlevel%.
  pause
  exit /b %errorlevel%
)
