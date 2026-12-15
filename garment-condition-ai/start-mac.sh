#!/bin/bash
# Start the ReWear website on a Mac.
# Usage (in Terminal, from this folder):   bash start-mac.sh
# The first run takes a few minutes (it installs what the site needs).
# Later runs start in a few seconds. Press Ctrl+C to stop the site.

cd "$(dirname "$0")" || exit 1

say_step() { printf "\n\033[1m%s\033[0m\n" "$1"; }
fail() { printf "\n\033[31m%s\033[0m\n\n" "$1"; exit 1; }

# 1. Find a suitable Python (3.10 to 3.12 work with every library this site uses).
PYTHON=""
for candidate in python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' 2>/dev/null; then
      PYTHON="$candidate"
      break
    fi
  fi
done
[ -n "$PYTHON" ] || fail "Python 3.12 is needed. Install it from https://www.python.org/downloads/release/python-3128/
(choose 'macOS 64-bit universal2 installer'), then run this again."

# 2. Create the private Python environment once.
if [ ! -x .venv/bin/python ]; then
  say_step "First-time setup: creating the Python environment..."
  "$PYTHON" -m venv .venv || fail "Could not create the Python environment."
fi

# 3. Install or update the libraries when requirements.txt changes.
STAMP=".venv/.requirements-installed"
if [ ! -f "$STAMP" ] || ! cmp -s requirements.txt "$STAMP"; then
  say_step "Installing what the website needs (this takes a few minutes the first time)..."
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r requirements.txt || fail "Installing failed. Check the internet connection and run this again."
  cp requirements.txt "$STAMP"
fi

# 4. Make sure the Gemini API key is set.
if ! grep -qE '^GEMINI_API_KEY=.+' .env 2>/dev/null; then
  say_step "The Gemini API key is missing."
  echo "Paste the key (it starts with AQ. or AIza) and press Enter:"
  read -r KEY
  KEY="$(printf '%s' "$KEY" | tr -d '[:space:]\"')"
  [ -n "$KEY" ] || fail "No key entered."
  printf 'GEMINI_API_KEY=%s\nGEMINI_MODEL=gemini-3.5-flash-lite\n' "$KEY" > .env
  echo "Saved. You won't be asked again."
fi

# 5. Pick a free port (5000 is often used by AirPlay on Macs).
PORT=5001
while lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; do PORT=$((PORT + 1)); done
URL="http://127.0.0.1:$PORT"

say_step "Starting ReWear at $URL"
echo "The browser will open by itself. Keep this window open during the demo."
echo "To stop the website, click this window and press Ctrl+C."
(sleep 3; open "$URL") &
PORT="$PORT" .venv/bin/python app.py
