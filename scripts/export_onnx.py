"""Export / tải sẵn các model ONNX vào assets/models/ (chỉ cần chạy 1 lần lúc chuẩn bị/deploy)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoclip_vn import config  # noqa: E402
from autoclip_vn.analysis import faces, onnx_ai  # noqa: E402
from autoclip_vn.cachefs import atomic_replace  # noqa: E402


def export_fcpe_onnx(out_path: Path | None = None, verify: bool = True) -> Path:
    """Export CFNaiveMelPE từ torchfcpe sang ONNX (mel -> latent), mặc định kiểm tra sai số số học."""
    import numpy as np
    import torch
    import torchfcpe

    out = Path(out_path) if out_path is not None else onnx_ai.fcpe_onnx_path()
    out.parent.mkdir(parents=True, exist_ok=True)

    infer_model = torchfcpe.spawn_bundled_infer_model(device="cpu")
    core = infer_model.model
    core.eval()

    class _FCPECoreWrapper(torch.nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.mod = mod

        def forward(self, mel: torch.Tensor) -> torch.Tensor:
            return self.mod(mel)

    wrapper = _FCPECoreWrapper(core).eval()
    dummy_mel = torch.randn(1, 100, onnx_ai.FCPE_N_MELS, dtype=torch.float32)

    def _build(tmp: Path) -> None:
        torch.onnx.export(
            wrapper,
            dummy_mel,
            str(tmp),
            opset_version=17,
            input_names=["mel"],
            output_names=["latent"],
            dynamic_axes={"mel": {1: "time"}, "latent": {1: "time"}},
            dynamo=False,
        )

    atomic_replace(out, _build)
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"[fcpe] Đã export: {out} ({size_mb:.1f} MB)")

    if verify:
        sr = 16000
        parts = []
        for hz, dur in ((220.0, 0.7), (329.63, 0.7), (523.25, 0.8), (783.99, 0.8)):
            t = np.arange(int(sr * dur), dtype=np.float32) / sr
            parts.append((0.5 * np.sin(2.0 * np.pi * hz * t)).astype(np.float32))
        y = np.concatenate(parts)
        n_frames = len(y) // 160

        with torch.no_grad():
            wav_t = torch.from_numpy(y).unsqueeze(0).unsqueeze(-1)
            f0_pt = infer_model.infer(
                wav_t, sr=sr, decoder_mode="local_argmax", threshold=0.006,
                f0_min=75.0, f0_max=1100.0, interp_uv=False,
                output_interp_target_length=n_frames,
            )[0, :, 0].cpu().numpy().astype(np.float64)
        f0_pt = np.where((f0_pt >= 75.0) & (f0_pt <= 1100.0), f0_pt, 0.0)

        f0_onnx, _ = onnx_ai.predict_fcpe_onnx(y, sr, n_frames, model_path=out)
        v_pt = f0_pt > 0
        v_on = f0_onnx > 0
        agree = float(np.mean(v_pt == v_on))
        both = v_pt & v_on
        med_diff = float(np.median(np.abs(f0_pt[both] - f0_onnx[both]))) if np.any(both) else 999.0
        print(f"[fcpe] Kiểm tra đối chiếu PyTorch vs ONNX: voiced_agreement={agree:.4f}, median_hz_diff={med_diff:.4f} Hz")
        if agree < 0.98 or med_diff >= 1.5:
            raise RuntimeError(f"Sai số fcpe.onnx vượt ngưỡng: agree={agree:.4f}, med_diff={med_diff:.4f} Hz")

    return out


def download_mdx_and_yunet(force: bool = False) -> tuple[Path | None, Path | None]:
    """Tải UVR-MDX-NET-Voc_FT.onnx và face_detection_yunet_2023mar.onnx vào assets/models/."""
    mdx = onnx_ai.mdx_vocal_path()
    if force or not mdx.is_file():
        urls = ([env] if (env := __import__("os").environ.get("AUTOCLIP_MDX_VOCAL_URL", "").strip()) else []) + list(onnx_ai.MDX_VOCAL_URLS)
        print(f"[mdx] Đang tải {mdx.name}...")
        onnx_ai.download_file(urls, mdx, min_bytes=10_000_000)
        print(f"[mdx] Xong: {mdx} ({mdx.stat().st_size / (1024 * 1024):.1f} MB)")
    else:
        print(f"[mdx] Đã có: {mdx} ({mdx.stat().st_size / (1024 * 1024):.1f} MB)")

    yunet = config.MODELS_DIR / faces.YUNET_PATH.name
    if force or not yunet.is_file():
        old_dir = faces.YUNET_PATH
        print(f"[yunet] Đang tải {yunet.name}...")
        onnx_ai.download_file([faces.YUNET_URL], yunet, min_bytes=100_000)
        print(f"[yunet] Xong: {yunet} ({yunet.stat().st_size / 1024:.1f} KB)")
        _ = old_dir
    else:
        print(f"[yunet] Đã có: {yunet} ({yunet.stat().st_size / 1024:.1f} KB)")

    return mdx, yunet


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export / tải các model ONNX vào assets/models/.")
    p.add_argument("--fcpe", action="store_true", help="Export CFNaiveMelPE -> assets/models/fcpe.onnx")
    p.add_argument("--download-mdx", action="store_true", help="Tải UVR-MDX-NET-Voc_FT.onnx và YuNet ONNX")
    p.add_argument("--all", action="store_true", help="Chạy cả export FCPE và tải MDX/YuNet")
    p.add_argument("--force", action="store_true", help="Ghi đè model đã có")
    p.add_argument("--no-verify", action="store_true", help="Bỏ qua bước kiểm tra sai số sau khi export")
    args = p.parse_args(argv)

    do_fcpe = args.fcpe or args.all or (not args.download_mdx)
    do_mdx = args.download_mdx or args.all

    if do_fcpe:
        export_fcpe_onnx(verify=not args.no_verify)
    if do_mdx:
        download_mdx_and_yunet(force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
