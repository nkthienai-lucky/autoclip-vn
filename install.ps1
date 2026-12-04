[CmdletBinding()]
param(
    [ValidateSet('', 'onnx-cpu', 'onnx-gpu', 'pytorch-gpu')]
    [string]$Mode = '',
    [int]$Port = 8765,
    [string]$Dir = 'autoclip-vn',
    [string]$RepoUrl = 'https://github.com/nkthienai-lucky/autoclip-vn.git',
    [switch]$NoStart
)

$ErrorActionPreference = 'Stop'
$MyPath = $MyInvocation.MyCommand.Path
if ($MyPath) {
    $ScriptDir = Split-Path -Parent $MyPath
} else {
    $ScriptDir = (Get-Location).Path
}
Set-Location $ScriptDir

if (-not (Test-Path "pyproject.toml")) {
    Write-Host "Chua thay ma nguon Autoclip VN o day - chuan bi git clone tu $RepoUrl ..." -ForegroundColor Cyan
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "Can cai git de tu clone ma nguon."
    }
    if ((Test-Path $Dir) -and (Test-Path (Join-Path $Dir "pyproject.toml"))) {
        Write-Host "-> Da co san thu muc $Dir, dung luon."
    } elseif (Test-Path $Dir) {
        $Items = Get-ChildItem -Force $Dir
        if ($Items.Count -gt 0) {
            throw "Thu muc $Dir da ton tai va khong rong."
        }
        & git clone --depth 1 $RepoUrl $Dir
    } else {
        & git clone --depth 1 $RepoUrl $Dir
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

if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
    Write-Host "ffmpeg       : Da cai"
} else {
    Write-Host "CANH BAO     : Chua co ffmpeg! Cai nhanh bang: winget install Gyan.FFmpeg" -ForegroundColor Yellow
}

$Recommended = if ($HasGpu) { 'onnx-gpu' } else { 'onnx-cpu' }

if (-not $Mode) {
    Write-Host ""
    Write-Host "Chon cau hinh cai dat (khuyen nghi: $Recommended):"
    Write-Host "  1) ONNX CPU      (~850 MB, khong can PyTorch - gon nhe cho may khong GPU roi)"
    Write-Host "  2) ONNX GPU      (~2.5 GB, NVIDIA CUDA - tach giong & do not nhanh, khong can PyTorch)"
    Write-Host "  3) PyTorch GPU   (~7.7 GB, danh cho dev - day du Demucs, torchfcpe & export ONNX)"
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

$env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
$UseUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
if (-not $UseUv) {
    Write-Host "Dang cai trinh quan ly goi uv..."
    try {
        irm https://astral.sh/uv/install.ps1 | iex
        $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
        $UseUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
    } catch {
        $UseUv = $false
    }
}

if ($UseUv) {
    if ($Mode -eq 'pytorch-gpu') {
        & uv sync --group gpu
    } else {
        if (-not (Test-Path ".venv")) {
            & uv venv --python 3.12 .venv
        }
        & uv pip install --python .\.venv\Scripts\python.exe -e ".[$Mode]"
        if ($Mode -eq 'onnx-gpu') {
            try { & uv pip uninstall --python .\.venv\Scripts\python.exe onnxruntime } catch {}
            & uv pip install --python .\.venv\Scripts\python.exe --reinstall --no-deps "onnxruntime-gpu>=1.19,<1.24"
        }
    }
} else {
    Write-Host "Khong dung duoc uv, chuyen sang venv + pip..."
    if (-not (Test-Path ".venv")) {
        & python -m venv .venv
    }
    & .\.venv\Scripts\python.exe -m pip install --upgrade pip
    if ($Mode -eq 'pytorch-gpu') {
        & .\.venv\Scripts\pip.exe install -e .
        & .\.venv\Scripts\pip.exe install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchaudio==2.8.0
        & .\.venv\Scripts\pip.exe install demucs==4.0.1 --no-deps
        & .\.venv\Scripts\pip.exe install torchcrepe torchfcpe onnx dora-search einops julius lameenc openunmix pyyaml tqdm nvidia-ml-py
    } else {
        & .\.venv\Scripts\pip.exe install -e ".[$Mode]"
        if ($Mode -eq 'onnx-gpu') {
            try { & .\.venv\Scripts\pip.exe uninstall -y onnxruntime } catch {}
            & .\.venv\Scripts\pip.exe install --force-reinstall --no-deps "onnxruntime-gpu>=1.19,<1.24"
        }
    }
}

Write-Host ""
Write-Host "Dang kiem tra / tai model ONNX (UVR-MDX-NET-Voc_FT.onnx & YuNet)..."
& .\.venv\Scripts\autoclip-vn.exe models download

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
    Start-Job -ScriptBlock { param($u) Start-Sleep -Seconds 2; Start-Process $u } -ArgumentList $Url | Out-Null
    & .\.venv\Scripts\autoclip-vn.exe serve --host 127.0.0.1 --port $Port
}
