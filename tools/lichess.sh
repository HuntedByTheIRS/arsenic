#!/usr/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BOT_DIR="${LICHESS_BOT_DIR:-$ROOT/tools/lichess-bot}"
CONFIG="${LICHESS_BOT_CONFIG:-$ROOT/tools/lichess-config.yml}"
BOOK_PATH="${LICHESS_BOOK-$ROOT/tools/arsenic_book.bin}"
TABLEBASE="${LICHESS_TABLEBASE-1}"
ENGINE="arsenic"
SETUP_ONLY=0
SETUP_BOT=0

usage() {
  echo "usage: tools/lichess.sh [--bot=arsenic|ratsbane] [arsenic|ratsbane] [--setup] [--setup-bot]"
  echo
  echo "Downloads lichess-bot, installs its Python dependencies, points it at the"
  echo "chosen engine, and runs the bot. LICHESS_API_KEY must be set in the environment."
  echo "  --setup       prepare everything and write the config, but do not connect"
  echo "  --setup-bot   upgrade the Lichess account to a bot account, with confirmation"
  echo "LICHESS_BOOK overrides the opening book path; set it to an empty string to disable the book."
  echo "LICHESS_TABLEBASE=0 disables Lichess endgame tablebase probing (enabled by default)."
  echo "LICHESS_MOVE_OVERHEAD sets lichess-bot's clock reserve in milliseconds (default 200)."
  echo "LICHESS_PONDER=0 disables pondering on the opponent's clock (enabled by default)."
}

select_bot() {
  case "$1" in
    arsenic|ratsbane) ENGINE="$1" ;;
    *)
      echo "invalid bot: $1 (expected arsenic or ratsbane)" >&2
      usage >&2
      exit 2
      ;;
  esac
}

while [[ $# -gt 0 ]]; do
  arg="$1"
  shift
  case "$arg" in
    arsenic|ratsbane) ENGINE="$arg" ;;
    --bot=*) select_bot "${arg#--bot=}" ;;
    --bot)
      if [[ $# -eq 0 ]]; then
        echo "--bot requires a value: arsenic or ratsbane" >&2
        usage >&2
        exit 2
      fi
      select_bot "$1"
      shift
      ;;
    --setup) SETUP_ONLY=1 ;;
    --setup-bot) SETUP_BOT=1 ;;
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
  "$LICHESS_API_KEY" "$ROOT/build/$ENGINE" "$ENGINE" \
  "${LICHESS_HASH:-256}" "${LICHESS_THREADS:-8}" "$BOOK_PATH" "$TABLEBASE" \
  "${LICHESS_MOVE_OVERHEAD:-200}" "${LICHESS_PONDER:-1}" <<'PY'
import json
import re
import sys
from pathlib import Path

default_path, config_path, token, engine_dir, engine_name, hash_mb, threads, book_path, tablebase, move_overhead, ponder = (
    sys.argv[1:12]
)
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
book_options = ""
if book_path:
    book_options = f", OwnBook: true, BookFile: {json.dumps(book_path)}"
tablebase_options = ""
if tablebase != "0":
    tablebase_options = ", UseTablebase: true"
replace_once(
    r"^  uci_options:[^\n]*\n(?:    [^\n]*\n)+",
    f"  uci_options: {{Hash: {hash_mb}, Threads: {threads}{book_options}{tablebase_options}}}\n",
)
replace_once(r"^  ponder:.*$",
             "  ponder: " + ("true" if ponder != "0" else "false"))
replace_once(r"^move_overhead:.*$", f"move_overhead: {move_overhead}")
Path(config_path).write_text(text)
PY
chmod 600 "$CONFIG"

if [[ $SETUP_BOT -eq 1 ]]; then
  account_info="$("$VENV/bin/python" - "$LICHESS_API_KEY" <<'PY'
import sys

import requests

token = sys.argv[1]
headers = {"Authorization": f"Bearer {token}"}

try:
    response = requests.get(
        "https://lichess.org/api/account", headers=headers, timeout=30
    )
except requests.RequestException as exc:
    raise SystemExit(f"error: could not contact lichess: {exc}")
if response.status_code == 401:
    raise SystemExit("error: LICHESS_API_KEY was rejected by lichess")
if not response.ok:
    raise SystemExit(
        f"error: checking the account failed with HTTP {response.status_code}"
    )

account = response.json()
print(account.get("username") or "unknown")
print(account.get("title") or "")
PY
)"
  username="${account_info%%$'\n'*}"
  title="${account_info#*$'\n'}"
  if [[ "${title,,}" == "bot" ]]; then
    echo "Account $username is already a Lichess bot account."
  else
    echo "This will upgrade the Lichess account $username to a bot account."
    echo "Bot accounts cannot play normal games and the upgrade cannot be undone."
    answer=""
    read -r -p "Upgrade to a bot account? [y/N] " answer || true
    answer="${answer,,}"
    if [[ "$answer" != "y" && "$answer" != "yes" ]]; then
      echo "Upgrade cancelled." >&2
      exit 1
    fi
    "$VENV/bin/python" - "$LICHESS_API_KEY" "$username" <<'PY'
import sys

import requests

token, username = sys.argv[1], sys.argv[2]
headers = {"Authorization": f"Bearer {token}"}

try:
    upgrade = requests.post(
        "https://lichess.org/api/bot/account/upgrade", headers=headers, timeout=30
    )
except requests.RequestException as exc:
    raise SystemExit(f"error: could not contact lichess: {exc}")
if not upgrade.ok:
    detail = upgrade.text.strip()
    suffix = f": {detail}" if detail else ""
    raise SystemExit(
        f"error: bot account upgrade failed with HTTP {upgrade.status_code}{suffix}"
    )

print(f"Upgraded {username} to a Lichess bot account.")
PY
  fi
fi

if [[ $SETUP_ONLY -eq 1 ]]; then
  echo "setup complete"
  echo "config: $CONFIG"
  echo "run: $VENV/bin/python $BOT_DIR/lichess-bot.py --config $CONFIG"
  exit 0
fi

cd "$BOT_DIR"
exec "$VENV/bin/python" "$BOT_DIR/lichess-bot.py" --config "$CONFIG"
