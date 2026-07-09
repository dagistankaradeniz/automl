#!/usr/bin/env bash
set -euo pipefail

echo "Stopping AutoML Platform..."
docker compose down
echo "All containers stopped."
