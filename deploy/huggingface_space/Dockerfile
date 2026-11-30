FROM python:3.10-slim

RUN useradd -m -u 1000 user

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /home/user/app

RUN pip install --no-cache-dir \
    "onnxruntime>=1.16.0" \
    "numpy>=1.24.0" \
    "opencv-python-headless>=4.8.0" \
    "scipy>=1.10.0" \
    "tqdm>=4.65.0"

COPY --chown=user:user deploy /home/user/app/deploy
COPY --chown=user:user docs /home/user/app/docs
COPY --chown=user:user scripts/download_weights.py /home/user/app/scripts/download_weights.py

USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    ARBDR_THREADS=2

EXPOSE 7860

CMD ["python", "deploy/web_server.py", "--host", "0.0.0.0", "--auto_download"]
