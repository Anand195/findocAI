#!/usr/bin/env bash
# Start all three services: Falcon model server, FastAPI backend, Streamlit frontend.
# Run from the repo root: bash start.sh

set -e

FALCON_PORT=7680
BACKEND_PORT=8000
FRONTEND_PORT=8501

echo "==> Starting Falcon model server on port $FALCON_PORT..."
python -m falcon_perception.server --config.port "$FALCON_PORT" &
FALCON_PID=$!

echo "==> Starting FastAPI backend on port $BACKEND_PORT..."
FALCON_SERVER_URL="http://localhost:$FALCON_PORT" \
  uvicorn backend.main:app --host 0.0.0.0 --port "$BACKEND_PORT" --reload &
BACKEND_PID=$!

echo "==> Starting Streamlit frontend on port $FRONTEND_PORT..."
streamlit run frontend/app.py --server.port "$FRONTEND_PORT" &
FRONTEND_PID=$!

echo ""
echo "All services started."
echo "  Falcon model server : http://localhost:$FALCON_PORT"
echo "  Backend API         : http://localhost:$BACKEND_PORT/docs"
echo "  Frontend UI         : http://localhost:$FRONTEND_PORT"
echo ""
echo "Press Ctrl+C to stop all services."

cleanup() {
  echo "Stopping services..."
  kill "$FALCON_PID" "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null || true
}
trap cleanup INT TERM

wait
