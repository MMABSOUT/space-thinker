#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE_NAME="${IMAGE_NAME:-robot-reasoning-api}"
CONTAINER_NAME="${CONTAINER_NAME:-robot-reasoning-service}"
PORT="${PORT:-8000}"
MODEL_PATH="${MODEL_PATH:-homebrewltd/AlphaSpace-1.5B}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.7}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_CONCURRENT_REQUESTS="${MAX_CONCURRENT_REQUESTS:-10}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-false}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${HOME}/.cache/huggingface}"

mkdir -p "${HF_CACHE_DIR}"

echo "Building image '${IMAGE_NAME}' from repository root: ${REPO_ROOT}"
docker build -f "${SCRIPT_DIR}/Dockerfile" -t "${IMAGE_NAME}" "${REPO_ROOT}"

if docker ps -a --format '{{.Names}}' | grep -Fxq "${CONTAINER_NAME}"; then
  echo "Stopping and removing existing container '${CONTAINER_NAME}'..."
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

DOCKER_ENV_ARGS=(
  -e "MODEL_PATH=${MODEL_PATH}"
  -e "PORT=8000"
  -e "GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION}"
  -e "MAX_MODEL_LEN=${MAX_MODEL_LEN}"
  -e "MAX_CONCURRENT_REQUESTS=${MAX_CONCURRENT_REQUESTS}"
  -e "USE_CHAT_TEMPLATE=${USE_CHAT_TEMPLATE}"
)

if [[ -n "${HF_TOKEN:-}" ]]; then
  DOCKER_ENV_ARGS+=(-e "HF_TOKEN=${HF_TOKEN}")
fi

echo "Starting container '${CONTAINER_NAME}' on port ${PORT}..."
docker run --gpus all \
  --restart unless-stopped \
  -p "${PORT}:8000" \
  -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
  "${DOCKER_ENV_ARGS[@]}" \
  -d --name "${CONTAINER_NAME}" \
  "${IMAGE_NAME}"

echo "Container started. Monitor logs with: docker logs -f ${CONTAINER_NAME}"
echo "Health check: curl http://localhost:${PORT}/health"