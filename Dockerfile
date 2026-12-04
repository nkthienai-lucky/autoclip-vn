# Bản CPU thuần ONNX (~700MB, không PyTorch): docker build -t autoclip . && docker run -p 8765:8765 -e AUTOCLIP_TOKEN=... -v $PWD/data:/app/data -v $PWD/out:/app/out autoclip
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock README.md ./
COPY autoclip_vn ./autoclip_vn
COPY assets ./assets
COPY notebooks ./notebooks
RUN uv pip install --system --no-cache ".[onnx-cpu]" \
 && autoclip-vn models download
ENV AUTOCLIP_DATA=/app/data
EXPOSE 8765
CMD ["autoclip-vn", "serve", "--host", "0.0.0.0", "--port", "8765"]
