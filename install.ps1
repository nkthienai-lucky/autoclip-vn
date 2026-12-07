[CmdletBinding()]
param(
    [ValidateSet('', 'onnx-cpu', 'onnx-gpu', 'pytorch-gpu')]
    [string]$Mode = '',
    [int]$Port = 8765,
    [string]$Dir = 'autoclip-vn',
    [string]$RepoUrl = 'https://github.com/nkthienai-lucky/autoclip-vn.git',
    [string]$ArchiveUrl = 'https://github.com/nkthienai-lucky/autoclip-vn/archive/refs/heads/main.zip',
    [switch]$NoStart
)

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

function Invoke-Checked {
    param([Parameter(Mandatory)][scriptblock]$Cmd)
    $global:LASTEXITCODE = 0
    & $Cmd
    if ($LASTEXITCODE -ne 0) {
        throw "Lenh that bai voi ma loi $LASTEXITCODE"
    }
}

$MyPath = $MyInvocation.MyCommand.Path
if ($MyPath) {
    $ScriptDir = Split-Path -Parent $MyPath
} else {
    $ScriptDir = (Get-Location).Path
}
Set-Location $ScriptDir

if (-not (Test-Path "pyproject.toml")) {
    Write-Host "Chua thay ma nguon Autoclip VN o day - dang tai ma nguon..." -ForegroundColor Cyan
    if ((Test-Path $Dir) -and (Test-Path (Join-Path $Dir "pyproject.toml"))) {
        Write-Host "-> Da co san thu muc $Dir, dung luon."
    } else {
        if (Test-Path $Dir) {
            $Items = Get-ChildItem -Force $Dir
            if ($Items.Count -gt 0) {
                throw "Thu muc $Dir da ton tai va khong rong."
            }
        }
        if (Get-Command git -ErrorAction SilentlyContinue) {
            Invoke-Checked { & git clone --depth 1 $RepoUrl $Dir }
        } else {
            Write-Host "Khong co git - tu tai file ZIP ma nguon tu GitHub..." -ForegroundColor Cyan
            $TmpZip = Join-Path $env:TEMP ("autoclip-src-" + [guid]::NewGuid().ToString("N") + ".zip")
            $TmpExtract = Join-Path $env:TEMP ("autoclip-ext-" + [guid]::NewGuid().ToString("N"))
            try {
                Invoke-WebRequest -UseBasicParsing -Uri $ArchiveUrl -OutFile $TmpZip
                Expand-Archive -Path $TmpZip -DestinationPath $TmpExtract -Force
                $Inner = Get-ChildItem -Directory $TmpExtract | Select-Object -First 1
                if (-not $Inner) { throw "Giai nen ma nguon that bai." }
                New-Item -ItemType Directory -Force -Path $Dir | Out-Null
                Copy-Item -Path (Join-Path $Inner.FullName "*") -Destination $Dir -Recurse -Force
            } finally {
                Remove-Item -Force -ErrorAction SilentlyContinue $TmpZip
                Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $TmpExtract
            }
        }
    }
    Set-Location $Dir
    $ScriptDir = (Get-Location).Path
}

Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  Autoclip VN - Cai dat tu dong (Windows)" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan

$CpuCores = $env:NUMBER_OF_PROCESSORS
$RamBytes = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
$RamGb = [math]::Round($RamBytes / 1GB, 1)
$DriveLetter = (Get-Location).Drive.Name
$FreeGb = [math]::Round((Get-PSDrive $DriveLetter).Free / 1GB, 1)

$HasGpu = $false
$GpuInfo = ""
$NvidCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($NvidCmd) {
    try {
        $GpuInfo = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
        if ($GpuInfo) { $HasGpu = $true }
    } catch {}
}

Write-Host "Thu muc      : $ScriptDir"
Write-Host "CPU / RAM    : $CpuCores luong · $RamGb GB RAM · Trong $FreeGb GB"
if ($HasGpu) {
    Write-Host "GPU NVIDIA   : $GpuInfo" -ForegroundColor Green
} else {
    Write-Host "GPU NVIDIA   : Khong phat hien (che do CPU)" -ForegroundColor Yellow
}

$BinDir = Join-Path $ScriptDir "bin"
$BundledFfmpeg = Join-Path $BinDir "ffmpeg.exe"
if ((Get-Command ffmpeg -ErrorAction SilentlyContinue) -or (Test-Path $BundledFfmpeg)) {
    if (Test-Path $BundledFfmpeg) {
        $env:Path = "$BinDir;$env:Path"
        Write-Host "ffmpeg       : Da co san trong bin\ffmpeg.exe"
    } else {
        Write-Host "ffmpeg       : Da cai"
    }
} else {
    Write-Host "ffmpeg       : Chua co - dang tu dong tai ban portable vao bin\ ..." -ForegroundColor Cyan
    $FfZip = Join-Path $env:TEMP ("ffmpeg-essentials-" + [guid]::NewGuid().ToString("N") + ".zip")
    $FfExt = Join-Path $env:TEMP ("ffmpeg-ext-" + [guid]::NewGuid().ToString("N"))
    try {
        New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
        Invoke-WebRequest -UseBasicParsing -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $FfZip
        Expand-Archive -Path $FfZip -DestinationPath $FfExt -Force
        $FfExe = Get-ChildItem -Path $FfExt -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1
        $FpExe = Get-ChildItem -Path $FfExt -Recurse -Filter "ffprobe.exe" | Select-Object -First 1
        if ($FfExe) { Copy-Item $FfExe.FullName (Join-Path $BinDir "ffmpeg.exe") -Force }
        if ($FpExe) { Copy-Item $FpExe.FullName (Join-Path $BinDir "ffprobe.exe") -Force }
        if (Test-Path $BundledFfmpeg) {
            $env:Path = "$BinDir;$env:Path"
            Write-Host "ffmpeg       : Da cai gon vao bin\ffmpeg.exe" -ForegroundColor Green
        } else {
            Write-Host "CANH BAO     : Khong thay ffmpeg.exe trong file tai ve. Cai nhanh bang: winget install Gyan.FFmpeg" -ForegroundColor Yellow
        }
    } catch {
        Write-Host "CANH BAO     : Tu tai ffmpeg that bai ($($_.Exception.Message)). Cai bang: winget install Gyan.FFmpeg" -ForegroundColor Yellow
    } finally {
        Remove-Item -Force -ErrorAction SilentlyContinue $FfZip
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $FfExt
    }
}

$Recommended = if ($HasGpu) { 'onnx-gpu' } else { 'onnx-cpu' }

if (-not $Mode) {
    Write-Host ""
    Write-Host "Chon cau hinh cai dat (khuyen nghi: $Recommended):"
    Write-Host "  1) ONNX CPU      (~700-850 MB, khong can PyTorch - gon nhe cho may khong GPU roi)"
    Write-Host "  2) ONNX GPU      (~1.5-2.5 GB, NVIDIA CUDA - tach giong & do not nhanh, khong can PyTorch)"
    Write-Host "  3) PyTorch GPU   (~7.5 GB, danh cho dev - day du Demucs, torchfcpe & export ONNX)"
    $DefaultNum = if ($Recommended -eq 'onnx-gpu') { '2' } else { '1' }
    $Choice = Read-Host "Nhap lua chon [1/2/3] (mac dinh $DefaultNum)"
    if (-not $Choice) { $Choice = $DefaultNum }
    switch ($Choice.Trim()) {
        '1' { $Mode = 'onnx-cpu' }
        'onnx-cpu' { $Mode = 'onnx-cpu' }
        '2' { $Mode = 'onnx-gpu' }
        'onnx-gpu' { $Mode = 'onnx-gpu' }
        '3' { $Mode = 'pytorch-gpu' }
        'pytorch-gpu' { $Mode = 'pytorch-gpu' }
        default { throw "Lua chon khong hop le: $Choice" }
    }
}

Write-Host ""
Write-Host "-> Cau hinh da chon: $Mode" -ForegroundColor Cyan

$env:Path = "$env:LOCALAPPDATA\uv\bin;$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
$UseUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
if (-not $UseUv) {
    Write-Host "Dang cai trinh quan ly goi uv (tu dong quan ly Python 3.12)..."
    try {
        irm https://astral.sh/uv/install.ps1 | iex
        $env:Path = "$env:LOCALAPPDATA\uv\bin;$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
        $UseUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
    } catch {
        $UseUv = $false
    }
}

if ($UseUv) {
    if ($Mode -eq 'pytorch-gpu') {
        Invoke-Checked { & uv sync --group gpu }
    } else {
        if (-not (Test-Path ".venv\Scripts\python.exe")) {
            Invoke-Checked { & uv venv --python 3.12 .venv }
        }
        Invoke-Checked { & uv pip install --python .\.venv\Scripts\python.exe -e ".[$Mode]" }
        if ($Mode -eq 'onnx-gpu') {
            try { & uv pip uninstall --python .\.venv\Scripts\python.exe onnxruntime | Out-Null } catch {}
            Invoke-Checked { & uv pip install --python .\.venv\Scripts\python.exe --reinstall --no-deps "onnxruntime-gpu>=1.19,<1.24" }
        }
    }
} else {
    Write-Host "Khong dung duoc uv, kiem tra Python 3.11 / 3.12..."
    $PyCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $PyCmd) {
        throw "Khong cai duoc uv va may cung chua co Python 3.11/3.12. Vui long tai ban Portable (.zip) hoac cai Python 3.12."
    }
    $PyVerOk = $false
    try {
        $verOut = & python -c "import sys; print(int((3,11) <= sys.version_info[:2] < (3,13)))" 2>$null
        if ($LASTEXITCODE -eq 0 -and ($verOut -join "").Trim() -eq "1") {
            $PyVerOk = $true
        }
    } catch {}
    if (-not $PyVerOk) {
        throw "Can Python 3.11 hoac 3.12 (khong dung Windows Store stub hay 3.10/3.13+)."
    }
    if (-not (Test-Path ".venv\Scripts\python.exe")) {
        Invoke-Checked { & python -m venv .venv }
    }
    Invoke-Checked { & .\.venv\Scripts\python.exe -m pip install --upgrade pip }
    if ($Mode -eq 'pytorch-gpu') {
        Invoke-Checked { & .\.venv\Scripts\pip.exe install -e . }
        Invoke-Checked { & .\.venv\Scripts\pip.exe install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchaudio==2.8.0 }
        Invoke-Checked { & .\.venv\Scripts\pip.exe install demucs==4.0.1 --no-deps }
        Invoke-Checked { & .\.venv\Scripts\pip.exe install torchcrepe torchfcpe onnx dora-search einops julius lameenc openunmix pyyaml tqdm nvidia-ml-py }
    } else {
        Invoke-Checked { & .\.venv\Scripts\pip.exe install -e ".[$Mode]" }
        if ($Mode -eq 'onnx-gpu') {
            try { & .\.venv\Scripts\pip.exe uninstall -y onnxruntime | Out-Null } catch {}
            Invoke-Checked { & .\.venv\Scripts\pip.exe install --force-reinstall --no-deps "onnxruntime-gpu>=1.19,<1.24" }
        }
    }
}

Write-Host ""
Write-Host "Dang kiem tra / tai model ONNX (UVR-MDX-NET-Voc_FT.onnx & YuNet)..."
Invoke-Checked { & .\.venv\Scripts\python.exe -m autoclip_vn.cli models download }

if ($Mode -eq 'pytorch-gpu' -and -not (Test-Path "assets\models\fcpe.onnx") -and (Test-Path "scripts\export_onnx.py")) {
    Write-Host "Dang export assets\models\fcpe.onnx..."
    & .\.venv\Scripts\python.exe scripts\export_onnx.py --fcpe
}

if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Da tao file .env mac dinh tu .env.example."
}

$Url = "http://127.0.0.1:$Port"
Write-Host ""
Write-Host "==================================================" -ForegroundColor Green
Write-Host "  Cai dat hoan tat!" -ForegroundColor Green
Write-Host "  Mo Studio tai: $Url" -ForegroundColor White
Write-Host "  Khoi dong lai sau nay bang: start.bat" -ForegroundColor Gray
Write-Host "==================================================" -ForegroundColor Green

if (-not $NoStart) {
    $HealthUrl = "$Url/api/health"
    Start-Process -WindowStyle Hidden -FilePath ".\.venv\Scripts\python.exe" -ArgumentList @("-m", "autoclip_vn.platform_compat", "--wait-open", $HealthUrl, $Url)
    Invoke-Checked { & .\.venv\Scripts\python.exe -m autoclip_vn.cli serve --host 127.0.0.1 --port $Port }
}
