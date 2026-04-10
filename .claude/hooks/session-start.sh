#!/bin/bash
set -euo pipefail

# Only run in Claude Code remote (web) sessions
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

REPO_DIR="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"

echo "==> Installing JavaScript dependencies..."
cd "$REPO_DIR"
npm install

echo "==> Installing Python dependencies..."
cd "$REPO_DIR/python_scripts"
pip install --quiet -r requirements-dev.txt

echo "==> Environment ready."
