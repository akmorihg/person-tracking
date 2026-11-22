# Telegram demo bot. The CUDA runtime ships inside the pip torch wheel, so the base image only
# needs a Python runtime; the host provides the driver through the NVIDIA container toolkit.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TMPDIR=/tmp \
    PT_ROOT=/app

# ffmpeg for H.264 (Telegram plays that inline), build-essential + headers for cython-bbox,
# libgl/libglib for OpenCV.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgl1 libglib2.0-0 libsm6 libxext6 build-essential g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Torch in its own layer: the biggest download, and it does not change when the code does.
RUN pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# Runtime deps. ByteTrack's tracker imports cv2/lap/cython_bbox even for numpy-only association.
RUN pip install numpy scipy pandas pyyaml tqdm filterpy pycocotools loguru thop tabulate lap \
                cython cython-bbox opencv-python-headless requests tensorboard h5py pillow six

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY splits ./splits
COPY scripts ./scripts
RUN pip install . --no-deps

# third_party/ and checkpoints/ are mounted read-only at run time: they are pinned clones and
# half a gigabyte of weights, neither belongs in an image layer.
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["python", "-m", "pt.telegram_bot"]
