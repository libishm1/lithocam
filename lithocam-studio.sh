#!/bin/sh
# lithocam studio launcher for Linux and macOS. All logic is in python/src/lithocam/launcher.py (docs/PLATFORMS.md).
# Python: $LITHOCAM_PYTHON, else the active virtual environment, else python3, else python.
# Usage: ./lithocam-studio.sh [--check] [--core DIR] [--offscreen] [studio options...]
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
py=${LITHOCAM_PYTHON:-}
if [ -z "$py" ] && [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
  py="$VIRTUAL_ENV/bin/python"
fi
if [ -z "$py" ]; then
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1; then py=$c; break; fi
  done
fi
if [ -z "$py" ]; then
  echo "lithocam: no Python found. Install Python 3.9 or newer, or set LITHOCAM_PYTHON to its path." >&2
  exit 9
fi
PYTHONPATH="$here/python/src${PYTHONPATH:+:$PYTHONPATH}" exec "$py" -m lithocam.launcher "$@"
