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

GPU_TEST_IMAGE="nvidia/cuda:12.3.1-base-ubuntu22.04"

docker_can_see_gpu() {
  docker run --rm --gpus all "$GPU_TEST_IMAGE" nvidia-smi >/dev/null 2>&1
}

# Make Docker able to see the GPU, fixing the two common Ubuntu failure modes
# in order: (1) NVIDIA Container Toolkit not installed/registered with
# Docker, (2) toolkit installed but no CDI device spec generated yet.
ensure_docker_gpu() {
  docker_can_see_gpu && return 0

  echo "Docker can't access the GPU yet; attempting to fix it (sudo may prompt for your password)..." >&2

  if ! command -v nvidia-ctk >/dev/null 2>&1; then
    echo "Installing NVIDIA Container Toolkit from NVIDIA's apt repo..." >&2
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    sudo apt-get update
    sudo apt-get install -y nvidia-container-toolkit
  fi

  echo "Configuring the Docker runtime for NVIDIA..." >&2
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
  docker_can_see_gpu && return 0

  echo "Generating the NVIDIA CDI device spec..." >&2
  if systemctl list-unit-files 2>/dev/null | grep -q '^nvidia-cdi-refresh\.service'; then
    sudo systemctl restart nvidia-cdi-refresh.service
  else
    sudo mkdir -p /var/run/cdi
    sudo nvidia-ctk cdi generate --output=/var/run/cdi/nvidia.yaml
  fi
  docker_can_see_gpu
}

if ! command -v nvidia-smi >/dev/null || ! nvidia-smi >/dev/null 2>&1; then
  echo "Warning: nvidia-smi not found or failed. GPU acceleration (and thumbnail" >&2
  echo "rendering) will not be available; SigLIP2 will fall back to CPU." >&2
  GPU_AVAILABLE=0
elif ensure_docker_gpu; then
  GPU_AVAILABLE=1
else
  cat <<EOF >&2
Error: Docker still cannot access the GPU after the automatic fixes
(toolkit install/registration, Docker restart, CDI spec generation).

Check manually:
  docker run --rm --gpus all $GPU_TEST_IMAGE nvidia-smi

and, if it still fails:
  nvidia-ctk cdi list
  journalctl -u docker --no-pager | tail -50
EOF
  exit 1
fi

if ! command -v git-lfs >/dev/null 2>&1; then
  echo "Installing git-lfs (the SigLIP2/tokenizer model files are stored in Git LFS)..." >&2
  sudo apt-get update
  sudo apt-get install -y git-lfs
fi
git lfs install --skip-repo

if [ -d "$INSTALL_DIR/.git" ]; then
  echo "Updating existing checkout at $INSTALL_DIR"
  git -C "$INSTALL_DIR" pull --ff-only
else
  echo "Cloning $REPO_URL into $INSTALL_DIR"
  git clone "$REPO_URL" "$INSTALL_DIR"
fi

cd "$INSTALL_DIR"
git lfs pull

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
