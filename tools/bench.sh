#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE="arsenic"
GAMES=10
MOVETIME=150
SF_DEPTH=2
TC=""
EXTRA=()

usage() {
  echo "usage: tools/bench.sh [--engine=arsenic|ratsbane] [--games N] [--movetime MS]"
  echo "                      [--depth N] [--tc SEC+INC] [--pgn FILE] [extra match.py options]"
  echo
  echo "Builds the chosen engine release binary if it is missing and runs it against"
  echo "Stockfish at a fixed search depth, then prints the score and Elo estimate."
  echo "Defaults: arsenic, 10 games, 150 ms per move, Stockfish depth 2."
  echo "Use --tc SEC+INC (for example --tc 10+0.1) for clock time controls instead"
  echo "of the default movetime and depth."
  echo
  echo "Extra arguments are passed to tools/match.py (for example --seed 7,"
  echo "--parallel 4, or --openings tools/openings.txt)."
}

require_value() {
  local flag="$1"
  if [[ $# -lt 2 || -z "${2:-}" ]]; then
    echo "error: $flag requires a value" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  arg="$1"
  shift
  case "$arg" in
    --engine=*) ENGINE="${arg#--engine=}" ;;
    --engine)
      require_value "$arg" "$@"
      ENGINE="$1"
      shift
      ;;
    --games=*) GAMES="${arg#--games=}" ;;
    --games)
      require_value "$arg" "$@"
      GAMES="$1"
      shift
      ;;
    --movetime=*) MOVETIME="${arg#--movetime=}" ;;
    --movetime)
      require_value "$arg" "$@"
      MOVETIME="$1"
      shift
      ;;
    --depth=*) SF_DEPTH="${arg#--depth=}" ;;
    --depth)
      require_value "$arg" "$@"
      SF_DEPTH="$1"
      shift
      ;;
    --tc=*) TC="${arg#--tc=}" ;;
    --tc)
      require_value "$arg" "$@"
      TC="$1"
      shift
      ;;
    -h|--help) usage; exit 0 ;;
    *)
      if [[ "$arg" == --pgn && $# -gt 0 ]]; then
        EXTRA+=("$arg" "$1")
        shift
      else
        EXTRA+=("$arg")
      fi
      ;;
  esac
done

case "$ENGINE" in
  arsenic|ratsbane) ;;
  *)
    echo "error: invalid engine: $ENGINE (expected arsenic or ratsbane)" >&2
    usage >&2
    exit 2
    ;;
esac

BIN="$ROOT/build/$ENGINE/$ENGINE"
if [[ ! -x "$BIN" ]]; then
  echo "building $ENGINE release binary"
  "$ROOT/build.sh" --release "$ENGINE"
fi

if [[ -n "$TC" ]]; then
  exec python3 "$ROOT/tools/match.py" \
    --a "$BIN" \
    --b stockfish \
    --games "$GAMES" \
    --a-tc "$TC" \
    --b-tc "$TC" \
    ${EXTRA[@]+"${EXTRA[@]}"}
else
  exec python3 "$ROOT/tools/match.py" \
    --a "$BIN" \
    --b stockfish \
    --games "$GAMES" \
    --a-movetime "$MOVETIME" \
    --b-depth "$SF_DEPTH" \
    ${EXTRA[@]+"${EXTRA[@]}"}
fi
