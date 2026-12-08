#!/usr/bin/env bash
# Robbot launcher — macOS / Linux.
# Opens the web UI in your browser.
set -e

cd "$(dirname "$0")"

# Default local workspace for generated files
export ROBBOT_HOME="${ROBBOT_HOME:-$HOME/robbot}"
mkdir -p "$ROBBOT_HOME" "$ROBBOT_HOME/credentials" "$ROBBOT_HOME/reports" "$ROBBOT_HOME/samples"

if [ ! -d ".venv" ]; then
    echo "ERROR: virtual environment not found."
    echo "       Run ./setup.sh first."
    exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "Starting Robbot — your browser will open shortly..."
exec streamlit run app.py "$@"
