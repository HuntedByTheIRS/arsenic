#!/usr/bin/bash
# Public self-play dataset download subsystem, sourced by build.sh.

net_download_positions() {
  local python="${PYTHON:-python3}"
  if ! command -v "$python" >/dev/null 2>&1; then
    echo "error: ./build.sh net needs python3 to run tools/nnue/arsenic_nnue.py" >&2
    return 1
  fi
  local helper="$ROOT/tools/nnue/arsenic_nnue.py"
  if [[ ! -f "$helper" ]]; then
    echo "error: missing dataset helper: $helper" >&2
    return 1
  fi
  local server="${NET_SERVER:-https://ttest.spectoria.dev}"
  local format="${NET_FORMAT:-bullet}"
  local default_out
  case "$format" in
    bullet) default_out="$BUILD_DIR/nnue/public-selfplay.data" ;;
    text) default_out="$BUILD_DIR/nnue/public-selfplay.txt" ;;
    *)
      echo "error: NET_FORMAT must be bullet or text, got: $format" >&2
      return 1
      ;;
  esac
  local out="${NET_OUT:-$default_out}"
  local manifest="${NET_MANIFEST:-$BUILD_DIR/nnue/public-selfplay.manifest.json}"
  local -a args=(
    dataset
    --server "$server"
    --format "$format"
    --out "$out"
    --manifest "$manifest"
  )
  if [[ "${NET_INCREMENTAL:-1}" != "0" ]]; then
    args+=(--incremental)
  fi
  if [[ "${NET_ALLOW_EMPTY:-0}" == "1" ]]; then
    args+=(--allow-empty)
  fi
  mkdir -p "$(dirname "$out")" "$(dirname "$manifest")"
  "$python" "$helper" "${args[@]}"
}
