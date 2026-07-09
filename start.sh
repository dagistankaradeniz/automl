#!/usr/bin/env bash
set -euo pipefail

echo "Starting AutoML Platform..."

echo "Creating data directories..."
mkdir -p backend/data/uploads backend/data/models

echo "Building and starting Docker containers..."
docker compose up -d --build

echo ""
echo "AutoML Platform is starting up!"
echo "  Frontend: http://localhost:5173"
echo "  Backend API: http://localhost:8000"
echo "  API Docs: http://localhost:8000/docs"
echo ""
echo "Check container status with: docker compose ps"
echo "View logs with: docker compose logs -f"
