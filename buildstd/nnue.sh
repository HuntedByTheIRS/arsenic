#!/usr/bin/bash
# Download and embed the official NNUE network for the build.

nnue_default_url="https://files.spectoria.dev/arsenic-nnue/arsenic.nnue"
nnue_default_sha256="ef4bdc4ebda5d317fb7973a8c71967b47e47cdb144af7e7b642ae4978bd1ff6f"

nnue_sha256_file() {
  local path="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$path" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$path" | awk '{print $1}'
  else
    python3 - "$path" <<'PY'
import hashlib, sys
print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())
PY
  fi
}

prepare_nnue() {
  local cache_dir="$BUILD_DIR/nnue"
  local net_file
  local expected
  local actual
  local url="${NNUE_URL:-$nnue_default_url}"
  local -a missing=()
  if ! command -v python3 >/dev/null 2>&1; then
    missing+=("python3")
  fi
  if [[ -z "${NNUE_FILE:-}" ]] &&
     ! command -v curl >/dev/null 2>&1 &&
     ! command -v wget >/dev/null 2>&1; then
    missing+=("curl or wget")
  fi
  if (( ${#missing[@]} > 0 )); then
    echo "error: preparing the embedded NNUE network needs: ${missing[*]}. Install the missing tools or pass NNUE_FILE=/path/to/net.nnue (still needs python3)." >&2
    exit 1
  fi
  mkdir -p "$cache_dir"

  if [[ -n "${NNUE_FILE:-}" ]]; then
    if [[ ! -f "$NNUE_FILE" ]]; then
      echo "error: NNUE_FILE does not exist: $NNUE_FILE" >&2
      exit 1
    fi
    net_file="$NNUE_FILE"
    expected="${NNUE_SHA256:-}"
    if [[ -n "$expected" && "$(nnue_sha256_file "$net_file")" != "$expected" ]]; then
      echo "error: NNUE_FILE SHA-256 does not match NNUE_SHA256" >&2
      exit 1
    fi
  else
    net_file="$cache_dir/arsenic.nnue"
    expected="${NNUE_SHA256:-$nnue_default_sha256}"
    if [[ ! -f "$net_file" || "$(nnue_sha256_file "$net_file")" != "$expected" ]]; then
      local temporary="$net_file.tmp.$$"
      rm -f "$temporary"
      if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 --connect-timeout 20 -o "$temporary" "$url" || {
          rm -f "$temporary"
          echo "error: failed to download NNUE network from $url" >&2
          exit 1
        }
      elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$temporary" "$url" || {
          rm -f "$temporary"
          echo "error: failed to download NNUE network from $url" >&2
          exit 1
        }
      else
        echo "error: curl or wget is required to download the NNUE network" >&2
        exit 1
      fi
      actual="$(nnue_sha256_file "$temporary")"
      if [[ "$actual" != "$expected" ]]; then
        rm -f "$temporary"
        echo "error: downloaded NNUE network SHA-256 $actual does not match $expected" >&2
        exit 1
      fi
      mv "$temporary" "$net_file"
    fi
  fi

  actual="$(nnue_sha256_file "$net_file")"
  if [[ -n "${NNUE_SHA256:-}" && "$actual" != "$NNUE_SHA256" ]]; then
    echo "error: NNUE network SHA-256 $actual does not match NNUE_SHA256=$NNUE_SHA256" >&2
    exit 1
  fi
  if [[ -z "${NNUE_FILE:-}" && "$actual" != "${NNUE_SHA256:-$nnue_default_sha256}" ]]; then
    echo "error: cached NNUE network SHA-256 $actual does not match ${NNUE_SHA256:-$nnue_default_sha256}" >&2
    exit 1
  fi

  local source_file="$cache_dir/embedded_network.cpp"
  local stamp_file="$cache_dir/embedded_network.sha256"
  if [[ ! -s "$source_file" || ! -f "$stamp_file" ||
        "$(cat "$stamp_file")" != "$actual" ]]; then
    if ! command -v python3 >/dev/null 2>&1; then
      echo "error: python3 is required to generate the embedded NNUE source" >&2
      exit 1
    fi
    python3 "$ROOT/buildstd/gen_embedded_nnue.py" \
      --input "$net_file" --output "$source_file" --sha256 "$actual" || exit 1
    printf '%s\n' "$actual" > "$stamp_file"
    echo "Embedded NNUE network $actual" >&2
  fi
  export TRIOXIDE_NNUE_SOURCE="$source_file"
}
