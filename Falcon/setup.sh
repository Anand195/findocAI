#!/usr/bin/env bash
# One-time setup: clone falcon-perception, install dependencies.
# Run from the Falcon project directory: bash setup.sh

set -e

echo "=== Falcon OCR Service Setup ==="
echo ""

# 1. Clone and install falcon-perception
if [ ! -d "falcon-perception" ]; then
  echo "==> Cloning falcon-perception..."
  git clone https://github.com/tiiuae/falcon-perception.git
fi

echo "==> Installing falcon-perception with OCR + server extras..."
cd falcon-perception
pip install -e ".[ocr,server,demo]"
cd ..

# 2. Install backend dependencies
echo "==> Installing backend dependencies..."
pip install -r backend/requirements.txt

# 3. Install frontend dependencies
echo "==> Installing frontend dependencies..."
pip install -r frontend/requirements.txt

echo ""
echo "=== Setup complete ==="
echo ""
echo "To start all services run: bash start.sh"
echo ""
echo "Or start individually:"
echo "  1. python -m falcon_perception.server"
echo "  2. uvicorn backend.main:app --reload"
echo "  3. streamlit run frontend/app.py"
