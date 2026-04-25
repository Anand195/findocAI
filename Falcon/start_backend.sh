#!/usr/bin/env bash
# Start only the FastAPI backend (assumes Falcon model server is already running).
# Usage: FALCON_SERVER_URL=http://localhost:7680 bash start_backend.sh

set -e

BACKEND_PORT=${BACKEND_PORT:-8000}
FALCON_SERVER_URL=${FALCON_SERVER_URL:-http://localhost:7680}

echo "Starting FastAPI backend on port $BACKEND_PORT"
echo "Pointing to Falcon server at $FALCON_SERVER_URL"

cd "$(dirname "$0")"
FALCON_SERVER_URL="$FALCON_SERVER_URL" \
  uvicorn backend.main:app --host 0.0.0.0 --port "$BACKEND_PORT" --reload
