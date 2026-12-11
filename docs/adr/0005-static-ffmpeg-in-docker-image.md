# ADR-0005: Static ffmpeg binary in the Docker image instead of Debian's ffmpeg package

- **Status:** Accepted
- **Date:** 2026-12-06
- **Introduced in:** `5135d47` (perf(docker): replace bloated Debian ffmpeg apt stack with static ffmpeg (~700 MB smaller))
- **Code:** `Dockerfile`, `docker-compose.kiri.yml`, guarded by `tests/test_packaging.py::test_kiri_docker_and_ci_packaging_files`

## Context

The Docker image is the "1 container" deployment for Docker and Kiri: a CPU-only build (`uv sync --extra onnx-cpu`)
that runs the Studio server. The app needs `ffmpeg` and `ffprobe`, and subtitle burn-in needs ffmpeg built with
libass (`autoclip-vn doctor` checks `media.libass`). The runtime stage was `python:3.12-slim` plus
`apt-get install ffmpeg`, which pulls in Debian's shared-library ffmpeg with its full dependency tree.
The portable release bundles already ship standalone `ffmpeg`/`ffprobe` binaries in `bin/`
(`.github/workflows/release-portable.yml` checks for them).

## Options considered

1. **Debian `ffmpeg` package** (previous) – maintained by the distro, but brings a large set of shared libraries the app
   does not use.
2. **Build ffmpeg from source in a builder stage** – full control, slow and complex builds. *Not discussed in the repo;
   listed for completeness.*
3. **Copy `ffmpeg`/`ffprobe` from a pinned static-build image** (`mwader/static-ffmpeg:7.1.1`) – chosen.

## Decision

- A multi-stage build: `FROM mwader/static-ffmpeg:7.1.1 AS ffmpeg-bin`, then
  `COPY --from=ffmpeg-bin /ffmpeg /usr/local/bin/ffmpeg` (and `ffprobe`) into the runtime stage.
- The runtime stage installs only `ca-certificates tzdata fontconfig libgomp1` from apt.
- The same commit deletes `__pycache__`/`.pyc` files from the virtualenv copied into the image.
- `tests/test_packaging.py` asserts that the Dockerfile uses `static-ffmpeg` and installs `fontconfig`, so the change
  is not silently reverted.

## Trade-offs

- Smaller image. The commit title states "~700 MB smaller"; no before/after measurement is recorded in the repo.
- ffmpeg updates are now manual: the image tag is pinned, and the Dependabot config added with
  `.github/dependabot.yml` (PR #3) covers only GitHub Actions and `uv.lock`, not the Dockerfile. Security fixes in
  ffmpeg need a deliberate tag bump (or a `docker` ecosystem entry in that file).
- Trust moves from Debian to a third-party image, pinned by tag (not digest).
- Only the Docker image changed: portable bundles ship their own ffmpeg binaries, and a dev checkout uses the
  system `ffmpeg`.
