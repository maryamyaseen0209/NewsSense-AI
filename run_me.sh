#!/usr/bin/env bash
# NewsSense AI for macOS / Linux: sets up on the first run, then starts the website.
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "Creating a Python environment (first run only)..."
  PYCMD=""
  for v in python3.12 python3.11 python3.10 python3; do
    if command -v "$v" >/dev/null 2>&1; then PYCMD="$v"; break; fi
  done
  [ -z "$PYCMD" ] && { echo "Python 3.10-3.12 not found. Install it from python.org."; exit 1; }
  "$PYCMD" -m venv .venv
fi
PY=.venv/bin/python

if [ ! -f .venv/installed.txt ]; then
  echo "Installing libraries (first run only)..."
  "$PY" -m pip install --upgrade pip >/dev/null
  "$PY" -m pip install fastapi uvicorn pydantic numpy pandas scipy scikit-learn joblib kagglehub
  "$PY" -m pip install fasttext || echo "fastText could not be installed; continuing without it."
  if "$PY" -m pip install spacy; then "$PY" -m spacy download en_core_web_sm || true; fi
  echo done > .venv/installed.txt
fi

if [ ! -f artifacts/results/metrics.json ]; then
  echo "Training the models (first run only, about 5 minutes)..."
  "$PY" scripts/train.py
fi

if [ -f artifacts/models/bert/config.json ]; then
  "$PY" -c "import torch, transformers" 2>/dev/null || "$PY" -m pip install torch transformers
  "$PY" -c "import json,sys; m=json.load(open('artifacts/results/metrics.json')); sys.exit(0 if 'BERT' in m.get('families',{}) else 1)" || "$PY" scripts/train.py --finalize-only
fi

echo "Starting NewsSense AI on http://localhost:8000  (Ctrl + C to stop)"
( sleep 6; (command -v open >/dev/null && open http://localhost:8000) || (command -v xdg-open >/dev/null && xdg-open http://localhost:8000) || true ) &
"$PY" -m uvicorn app.main:app --port 8000
