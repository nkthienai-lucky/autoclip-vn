from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_and_lock_exclude_gui_opencv_and_scenedetect():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "scenedetect" not in pyproject
    assert '"opencv-python>=' not in pyproject
    assert "opencv-python-headless" in pyproject

    lock_text = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "opencv-python"\n' not in lock_text
    assert 'name = "scenedetect"\n' not in lock_text
    assert 'name = "opencv-python-headless"\n' in lock_text


def test_kiri_docker_and_ci_packaging_files():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "static-ffmpeg" in dockerfile
    assert "fontconfig" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "/api/health" in dockerfile
    assert "PRELOAD_MODELS" in dockerfile
    assert "tzdata" in dockerfile
    assert "libgl1" not in dockerfile
    assert "uv sync --frozen --no-dev --extra onnx-cpu" in dockerfile

    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".venv" in dockerignore
    assert "tests" in dockerignore

    compose = (ROOT / "docker-compose.kiri.yml").read_text(encoding="utf-8")
    assert "127.0.0.1:${AUTOCLIP_PORT:-8765}:8765" in compose
    assert "autoclip.kiri.local" in compose
    assert "--allow-no-token" in compose

    workflow = (ROOT / ".github/workflows/release-portable.yml").read_text(encoding="utf-8")
    assert "win-x64" in workflow and "macos-arm64" in workflow and "linux-x64" in workflow
    assert "build_portable.py" in workflow
    assert "ffmpeg.exe" in workflow and "ffprobe.exe" in workflow

    builder_txt = (ROOT / "scripts/build_portable.py").read_text(encoding="utf-8")
    assert "EXTERNALLY-MANAGED" in builder_txt
    assert "uv" in builder_txt and "export" in builder_txt and "--frozen" in builder_txt
    assert "--break-system-packages" in builder_txt

    run_kiri_bat = (ROOT / "scripts/run-kiri.bat").read_text(encoding="utf-8")
    assert "EnableDelayedExpansion" in run_kiri_bat
    assert "!USE_MODE!" in run_kiri_bat

    install_ps1 = (ROOT / "install.ps1").read_text(encoding="utf-8")
    assert "Invoke-Checked" in install_ps1
    assert "Copy-Item" in install_ps1
    assert "platform_compat" in install_ps1

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "PySceneDetect" not in readme

    for rel in ("scripts/run-kiri.sh", "scripts/run-kiri.bat"):
        assert (ROOT / rel).is_file(), rel


def test_build_portable_dry_run_all_targets(tmp_path: Path):
    script = ROOT / "scripts" / "build_portable.py"
    for target in ("win-x64", "macos-arm64", "linux-x64"):
        proc = subprocess.run(
            [sys.executable, str(script), "--target", target, "--out-dir", str(tmp_path), "--dry-run"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        assert "Portable bundle OK" in proc.stdout

        bundle = tmp_path / f"AutoClip-VN-{target}"
        assert (bundle / "assets" / "fonts").is_dir()
        assert (bundle / "assets" / "models" / ".gitkeep").is_file()
        assert (bundle / "notebooks").is_dir()
        assert (bundle / "README-QUICKSTART.txt").is_file()

        bat = (bundle / "AutoClip-VN.bat").read_text(encoding="utf-8")
        assert "AUTOCLIP_HOME" in bat
        assert "autoclip_vn.platform_compat --wait-open" in bat
        assert "-m autoclip_vn.cli serve" in bat
        assert ".venv\\Scripts\\autoclip-vn.exe" not in bat

        cmd = (bundle / "AutoClip-VN.command").read_text(encoding="utf-8")
        assert "AUTOCLIP_HOME" in cmd
        assert "autoclip_vn.platform_compat --wait-open" in cmd
        assert "-m autoclip_vn.cli serve" in cmd

        sh = (bundle / "start.sh").read_text(encoding="utf-8")
        assert "AUTOCLIP_HOME" in sh
        assert "autoclip_vn.platform_compat --wait-open" in sh
        assert "-m autoclip_vn.cli serve" in sh


def test_shell_scripts_bash_syntax():
    if shutil.which("bash") is None:
        pytest.skip("bash not available")
    proc = subprocess.run(
        ["bash", "-n", "start.sh", "install.sh", "scripts/run-kiri.sh"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
