#!/usr/bin/env bash
# Linux / macOS: create venv and install MiniVideoPoet dependencies.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"

if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi

PY=".venv/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r requirements.txt

echo
echo "Setup complete. Activate with: source .venv/bin/activate"
echo "Then run: bash run_smoke.sh"
