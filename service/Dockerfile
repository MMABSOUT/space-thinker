FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip3 install --no-cache-dir --upgrade pip

# Install Python dependencies first for better layer caching
COPY service/requirements.txt ./requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy shared utilities and service source (build context is repository root)
COPY utils.py ./utils.py
COPY service/api.py ./api.py
COPY service/client.py ./client.py

# Runtime defaults (override with docker run -e or docker-compose)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/root/.cache/huggingface \
    MODEL_PATH=homebrewltd/AlphaSpace-1.5B \
    HOST=0.0.0.0 \
    PORT=8000 \
    GPU_MEMORY_UTILIZATION=0.7 \
    MAX_MODEL_LEN=4096 \
    MAX_CONCURRENT_REQUESTS=10 \
    USE_CHAT_TEMPLATE=false

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD python3 -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health')" || exit 1

# Start the FastAPI server (engine initializes inside FastAPI lifespan)
CMD ["sh", "-c", "exec uvicorn api:app --host \"${HOST}\" --port \"${PORT}\""]