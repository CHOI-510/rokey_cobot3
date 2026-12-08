#!/usr/bin/env bash
# Stop a local USD Search deployment (started with deploy_usd_search_local.sh)
# without removing its containers/volumes. Resume later with
# start_usd_search_local.sh (fast, no rebuild).
#
# Usage:
#   ./tools/stop_usd_search_local.sh [install_dir]
set -euo pipefail

INSTALL_DIR="${1:-$HOME/usd-search-server}"
[ -d "$INSTALL_DIR" ] || { echo "Not found: $INSTALL_DIR (nothing deployed there?)" >&2; exit 1; }
cd "$INSTALL_DIR"

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  docker compose -f docker-compose.yml -f docker-compose.gpu-plugins.yml stop
else
  docker compose -f docker-compose.yml stop
fi

echo "USD Search containers stopped. Resume with: ./tools/start_usd_search_local.sh"
