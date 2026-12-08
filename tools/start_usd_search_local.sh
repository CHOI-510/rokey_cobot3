#!/usr/bin/env bash
# Resume a local USD Search deployment that was stopped (via
# stop_usd_search_local.sh, `docker compose stop`, a reboot, etc.), without
# rebuilding images. For a fresh install, use deploy_usd_search_local.sh
# instead (it clones the repo and builds the images).
#
# Usage:
#   ./tools/start_usd_search_local.sh [install_dir]
set -euo pipefail

INSTALL_DIR="${1:-$HOME/usd-search-server}"
[ -d "$INSTALL_DIR" ] || { echo "Not found: $INSTALL_DIR. Run deploy_usd_search_local.sh first." >&2; exit 1; }
cd "$INSTALL_DIR"

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  docker compose -f docker-compose.yml -f docker-compose.gpu-plugins.yml up -d
else
  docker compose -f docker-compose.yml up -d
fi

cat <<'EOF'

USD Search is starting. It can take ~60s to become healthy.

Check it:
  curl -fsS http://localhost:8080/ >/dev/null && echo OK

Then use it from the project root with:
  USD_SEARCH_API_URL=http://localhost:8080 python3 tools/usd_search.py "your query"
EOF
