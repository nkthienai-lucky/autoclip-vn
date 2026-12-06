@echo off
setlocal EnableExtensions EnableDelayedExpansion
set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "ROOT_DIR=%%~fI"
cd /d "%ROOT_DIR%"

set "COMPOSE_FILE=%ROOT_DIR%\docker-compose.kiri.yml"
if "%AUTOCLIP_PORT%"=="" set "AUTOCLIP_PORT=8765"
set "BUILD_FLAG="
set "ACTION=up"

:parse
if "%~1"=="" goto done_args
if /I "%~1"=="--build" (
  set "BUILD_FLAG=--build"
  shift
  goto parse
)
if /I "%~1"=="--stop" (
  set "ACTION=stop"
  shift
  goto parse
)
if /I "%~1"=="--logs" (
  set "ACTION=logs"
  shift
  goto parse
)
if /I "%~1"=="--port" (
  if "%~2"=="" (
    echo Thieu gia tri cho --port.
    exit /b 2
  )
  set "AUTOCLIP_PORT=%~2"
  shift
  shift
  goto parse
)
echo Tham so khong hop le: %~1
exit /b 2

:done_args
set "USE_MODE="
where kiri >nul 2>&1
if !errorlevel!==0 (
  kiri compose version >nul 2>&1
  if !errorlevel!==0 set "USE_MODE=kiri"
)
if "!USE_MODE!"=="" (
  where docker >nul 2>&1
  if !errorlevel!==0 (
    docker context inspect kiri >nul 2>&1
    if !errorlevel!==0 (
      set "USE_MODE=docker-kiri"
    ) else (
      set "USE_MODE=docker"
    )
  )
)

if "!USE_MODE!"=="" (
  echo Chua tim thay Kiri hoac Docker Desktop trong PATH.
  echo Cai Kiri gon nhe tai: https://runkiri.com/releases
  pause
  exit /b 1
)

if /I "%ACTION%"=="stop" (
  if "!USE_MODE!"=="kiri" kiri compose -f "%COMPOSE_FILE%" down
  if "!USE_MODE!"=="docker-kiri" docker --context kiri compose -f "%COMPOSE_FILE%" down
  if "!USE_MODE!"=="docker" docker compose -f "%COMPOSE_FILE%" down
  exit /b !errorlevel!
)

if /I "%ACTION%"=="logs" (
  if "!USE_MODE!"=="kiri" kiri compose -f "%COMPOSE_FILE%" logs -f autoclip
  if "!USE_MODE!"=="docker-kiri" docker --context kiri compose -f "%COMPOSE_FILE%" logs -f autoclip
  if "!USE_MODE!"=="docker" docker compose -f "%COMPOSE_FILE%" logs -f autoclip
  exit /b !errorlevel!
)

if not exist "%ROOT_DIR%\data" mkdir "%ROOT_DIR%\data"
if not exist "%ROOT_DIR%\out" mkdir "%ROOT_DIR%\out"
if not exist "%ROOT_DIR%\work" mkdir "%ROOT_DIR%\work"

echo Dang khoi dong AutoClip-VN ^(!USE_MODE!^)...
if "!USE_MODE!"=="kiri" kiri compose -f "%COMPOSE_FILE%" up -d %BUILD_FLAG%
if "!USE_MODE!"=="docker-kiri" docker --context kiri compose -f "%COMPOSE_FILE%" up -d %BUILD_FLAG%
if "!USE_MODE!"=="docker" docker compose -f "%COMPOSE_FILE%" up -d %BUILD_FLAG%
if errorlevel 1 (
  echo Khoi dong container that bai.
  pause
  exit /b 1
)

set "URL=http://127.0.0.1:%AUTOCLIP_PORT%"
echo Dang cho Studio san sang tai %URL% ...
powershell -NoProfile -Command "$u='%URL%/api/health'; $ok=$false; for($i=0;$i -lt 120;$i++){ try { $r=Invoke-WebRequest -UseBasicParsing -Uri $u -TimeoutSec 2; if($r.StatusCode -eq 200){ $ok=$true; break } } catch {}; Start-Sleep -Milliseconds 500 }; if($ok){ Start-Process '%URL%' } else { Write-Host 'Chua thay Studio phan hoi sau 60s.' }"
echo Luu y neu dung 'kiri share autoclip-vn': hay dat Access Token trong Tab Cai dat va bo sung domain share vao AUTOCLIP_ALLOW_HOSTS.
