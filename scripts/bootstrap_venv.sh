#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY_BIN="${PY_BIN:-}"

if [[ -z "$PY_BIN" ]]; then
  # Prefer Homebrew Python (OpenSSL-backed) on Apple Silicon.
  if [[ -x "/opt/homebrew/opt/python@3.12/bin/python3.12" ]]; then
    PY_BIN="/opt/homebrew/opt/python@3.12/bin/python3.12"
  elif command -v python3.12 >/dev/null 2>&1; then
    PY_BIN="$(command -v python3.12)"
  elif command -v python3 >/dev/null 2>&1; then
    PY_BIN="$(command -v python3)"
  else
    echo "No python3 found on PATH."
    exit 1
  fi
fi

echo "Using Python: $PY_BIN"
"$PY_BIN" -c 'import ssl,sys; print("Python:", sys.version.split()[0]); print("SSL:", ssl.OPENSSL_VERSION)'

echo "Recreating venv at: $ROOT_DIR/.venv"
rm -rf .venv
"$PY_BIN" -m venv .venv

source .venv/bin/activate
python -m pip install --upgrade pip --disable-pip-version-check --no-input
python -m pip install -r requirements.txt --disable-pip-version-check --no-input

echo "Done. Activate with: source .venv/bin/activate"

