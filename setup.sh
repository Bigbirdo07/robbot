#!/usr/bin/env bash
# Robbot setup — macOS / Linux.
# Run once after cloning: ./setup.sh
set -e

cd "$(dirname "$0")"

# Local workspace where user-generated files live.
export ROBBOT_HOME="${ROBBOT_HOME:-$HOME/robbot}"
echo "Using ROBBOT_HOME=$ROBBOT_HOME"

# Find a Python 3.10+ interpreter
if command -v python3 >/dev/null 2>&1; then
    PY=python3
elif command -v python >/dev/null 2>&1; then
    PY=python
else
    echo "ERROR: Python 3 is not installed."
    echo "       Install it from https://www.python.org/downloads/  or  brew install python3"
    exit 1
fi

PY_VERSION=$("$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Using $PY ($PY_VERSION)"

# Build a fresh virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment in .venv ..."
    "$PY" -m venv .venv
fi

# Activate and install
# shellcheck disable=SC1091
source .venv/bin/activate

echo "Upgrading pip ..."
python -m pip install --upgrade pip --quiet

echo "Installing dependencies (this may take a few minutes the first time) ..."
python -m pip install -r requirements.txt

# Make sure runtime folders exist
mkdir -p "$ROBBOT_HOME" "$ROBBOT_HOME/credentials" "$ROBBOT_HOME/reports" "$ROBBOT_HOME/samples"

cat <<'EOF'

----------------------------------------
  Robbot setup complete!
----------------------------------------
Next steps:
  1. Drop your shared Google service-account JSON into:
       $ROBBOT_HOME/credentials/credentials.json
  2. Launch the app:
       ./run.sh
EOF
