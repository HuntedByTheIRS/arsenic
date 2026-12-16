#!/usr/bin/bash
# Profile-guided optimization flag subsystem, sourced by build.sh.

use_pgo=0
PGO_PROFILE_DIR=""

pgo_parse_flag() {
  case "$1" in
    --pgo) use_pgo=1; return 0 ;;
    *) return 1 ;;
  esac
}

pgo_prepare() {
  local build_dir="$1"
  PGO_PROFILE_DIR="$(cd "$build_dir" && pwd)/pgo-profile"
  rm -rf "$PGO_PROFILE_DIR"
  mkdir -p "$PGO_PROFILE_DIR"
}

pgo_generate_flags() {
  printf '%s' "-fprofile-generate=$PGO_PROFILE_DIR"
}

pgo_use_flags() {
  printf '%s' "-fprofile-use=$PGO_PROFILE_DIR -fprofile-correction -Wno-missing-profile"
}

pgo_train() {
  local binary="$1"
  printf '%s\n' \
    'bench 8' \
    'position startpos' \
    'go perft 6' \
    'position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1' \
    'go perft 5' \
    'position fen r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1' \
    'go perft 5' \
    'quit' | "$binary" > /dev/null
}
