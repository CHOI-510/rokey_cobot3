#!/usr/bin/env bash
# Deploy a local NVIDIA Omniverse USD Search instance via Docker Compose.
#
# Run this on a Linux machine with an NVIDIA GPU + nvidia-container-toolkit
# configured (the hosted demo this repo's tools/usd_search.py talks to by
# default is limited to a small Isaac sample index; a local deployment
# indexes the full default public asset bucket instead).
#
# Usage:
#   ./tools/deploy_usd_search_local.sh [install_dir]
#
# After it's up, point tools/usd_search.py at it:
#   USD_SEARCH_API_URL=http://localhost:8080 python3 tools/usd_search.py "forklift"
set -euo pipefail

REPO_URL="https://github.com/NVIDIA-Omniverse/usd-search.git"
INSTALL_DIR="${1:-$HOME/usd-search-server}"

command -v docker >/dev/null || { echo "docker is required" >&2; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "docker compose v2 is required" >&2; exit 1; }

if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
  echo "Warning: nvidia-smi not found or failed. GPU acceleration (and thumbnail" >&2
  echo "rendering) will not be available; SigLIP2 will fall back to CPU." >&2
  GPU_AVAILABLE=0
elif ! docker run --rm --gpus all nvidia/cuda:12.3.1-base-ubuntu22.04 nvidia-smi >/dev/null 2>&1; then
  # nvidia-smi works on the host, but Docker itself can't reach the GPU: the
  # NVIDIA Container Toolkit isn't registered with the Docker daemon.
  cat <<'EOF' >&2
Error: nvidia-smi works on the host, but Docker cannot access the GPU
("could not select device driver \"nvidia\" with capabilities: [[gpu]]").
This means the NVIDIA Container Toolkit isn't set up for Docker. On Ubuntu,
install it from NVIDIA's own apt repo (it's not in Ubuntu's default repos):

  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
  sudo apt-get update
  sudo apt-get install -y nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker

Verify with:
  docker run --rm --gpus all nvidia/cuda:12.3.1-base-ubuntu22.04 nvidia-smi

Then re-run this script.
EOF
  exit 1
else
  GPU_AVAILABLE=1
fi

if [ -d "$INSTALL_DIR/.git" ]; then
  echo "Updating existing checkout at $INSTALL_DIR"
  git -C "$INSTALL_DIR" pull --ff-only
else
  echo "Cloning $REPO_URL into $INSTALL_DIR"
  git clone "$REPO_URL" "$INSTALL_DIR"
fi

cd "$INSTALL_DIR"

if [ "$GPU_AVAILABLE" -eq 1 ]; then
  docker compose -f docker-compose.yml -f docker-compose.gpu-plugins.yml up -d --build
else
  docker compose -f docker-compose.yml up -d --build
fi

cat <<'EOF'

USD Search is starting. It can take ~60s to become healthy.

Check it:
  curl -fsS http://localhost:8080/ >/dev/null && echo OK

Then use it from the project root with:
  USD_SEARCH_API_URL=http://localhost:8080 python3 tools/usd_search.py "your query"

(No auth is needed for the default local Docker Compose setup.)
EOF
