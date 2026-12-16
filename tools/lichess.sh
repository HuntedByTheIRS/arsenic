#!/usr/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BOT_DIR="${LICHESS_BOT_DIR:-$ROOT/tools/lichess-bot}"
CONFIG="${LICHESS_BOT_CONFIG:-$ROOT/tools/lichess-config.yml}"
ENGINE="arsenic"
SETUP_ONLY=0

usage() {
  echo "usage: tools/lichess.sh [arsenic|ratsbane] [--setup]"
  echo
  echo "Downloads lichess-bot, installs its Python dependencies, points it at the"
  echo "chosen engine, and runs the bot. LICHESS_API_KEY must be set in the environment."
  echo "  --setup   prepare everything and write the config, but do not connect"
}

for arg in "$@"; do
  case "$arg" in
    arsenic|ratsbane) ENGINE="$arg" ;;
    --setup) SETUP_ONLY=1 ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "unknown argument: $arg" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${LICHESS_API_KEY:-}" ]]; then
  echo "error: LICHESS_API_KEY is not set" >&2
  echo "create a token at https://lichess.org/account/oauth/token and export LICHESS_API_KEY" >&2
  exit 1
fi

if [[ ! -d "$BOT_DIR" ]]; then
  mkdir -p "$(dirname "$BOT_DIR")"
  echo "downloading lichess-bot into $BOT_DIR"
  git clone --depth 1 https://github.com/lichess-bot-devs/lichess-bot.git "$BOT_DIR"
fi

ENGINE_BIN="$ROOT/build/$ENGINE/$ENGINE"
if [[ ! -x "$ENGINE_BIN" ]]; then
  echo "building $ENGINE release binary"
  "$ROOT/build.sh" --release "$ENGINE"
fi

VENV="$BOT_DIR/.venv"
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "creating Python environment in $VENV"
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV"
  else
    python3 -m venv "$VENV"
  fi
fi

if [[ ! -f "$VENV/.deps-installed" || "$BOT_DIR/requirements.txt" -nt "$VENV/.deps-installed" ]]; then
  echo "installing lichess-bot dependencies"
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV/bin/python" -r "$BOT_DIR/requirements.txt"
  else
    "$VENV/bin/python" -m pip install -r "$BOT_DIR/requirements.txt"
  fi
  touch "$VENV/.deps-installed"
fi

echo "writing lichess-bot config for $ENGINE"
umask 077
"$VENV/bin/python" - "$BOT_DIR/config.yml.default" "$CONFIG" \
  "$LICHESS_API_KEY" "$ROOT/build/$ENGINE" "$ENGINE" <<'PY'
import json
import re
import sys
from pathlib import Path

default_path, config_path, token, engine_dir, engine_name = sys.argv[1:6]
text = Path(default_path).read_text()


def replace_once(pattern: str, replacement: str) -> None:
    global text
    new_text, count = re.subn(
        pattern, lambda _match: replacement, text, count=1, flags=re.MULTILINE
    )
    if count != 1:
        raise SystemExit(f"config template line not found: {pattern}")
    text = new_text


replace_once(r"^token:.*$", f"token: {json.dumps(token)}")
replace_once(r"^  dir:.*$", f"  dir: {json.dumps(engine_dir)}")
replace_once(r"^  name:.*$", f"  name: {json.dumps(engine_name)}")
replace_once(r"^  uci_options:[^\n]*\n(?:    [^\n]*\n)+", "  uci_options: {}\n")
replace_once(r"^  ponder: true.*$", "  ponder: false")
Path(config_path).write_text(text)
PY
chmod 600 "$CONFIG"

if [[ $SETUP_ONLY -eq 1 ]]; then
  echo "setup complete"
  echo "config: $CONFIG"
  echo "run: $VENV/bin/python $BOT_DIR/lichess-bot.py --config $CONFIG"
  exit 0
fi

cd "$BOT_DIR"
exec "$VENV/bin/python" "$BOT_DIR/lichess-bot.py" --config "$CONFIG"
