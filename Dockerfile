# Bản CPU để chạy trên server: docker build -t autoclip . && docker run -p 8765:8765 -e AUTOCLIP_TOKEN=... -v $PWD/data:/app/data -v $PWD/out:/app/out autoclip
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock README.md ./
COPY autoclip_vn ./autoclip_vn
COPY assets ./assets
RUN uv pip install --system --no-cache . \
 && uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchaudio==2.8.0 \
 && uv pip install --system --no-cache demucs==4.0.1 --no-deps \
 && uv pip install --system --no-cache dora-search einops julius lameenc openunmix pyyaml tqdm torchcrepe
ENV AUTOCLIP_DATA=/app/data
EXPOSE 8765
CMD ["autoclip-vn", "serve", "--host", "0.0.0.0", "--port", "8765"]
