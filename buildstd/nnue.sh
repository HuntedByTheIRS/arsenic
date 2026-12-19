#!/usr/bin/bash
# Download and embed the official NNUE network for the build.

nnue_default_base="https://files.spectoria.dev/arsenic-nnue"
nnue_default_url="$nnue_default_base/arsenic.nnue"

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

nnue_download() {
  local url="$1"
  local output="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 --connect-timeout 20 -o "$output" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$output" "$url"
  else
    echo "error: curl or wget is required to download $url" >&2
    return 1
  fi
}

nnue_manifest_sha() {
  python3 - "$1" <<'PY'
import json, sys
try:
    manifest = json.load(open(sys.argv[1], encoding="utf-8"))
    sha = manifest["sha256"]["nnue"]
except (OSError, ValueError, KeyError, TypeError) as error:
    raise SystemExit(f"invalid NNUE manifest: {error}")
if not isinstance(sha, str) or len(sha) != 64:
    raise SystemExit("invalid NNUE manifest sha256.nnue")
print(sha.lower())
PY
}

prepare_nnue() {
  local cache_dir="$BUILD_DIR/nnue"
  local net_file
  local expected
  expected="$(printf '%s' "${NNUE_SHA256:-}" | tr 'A-F' 'a-f')"
  local actual
  local base_url="${NNUE_BASE_URL:-$nnue_default_base}"
  local url="${NNUE_URL:-$base_url/arsenic.nnue}"
  local manifest_url="${NNUE_MANIFEST_URL:-${url%/*}/manifest.json}"
  local manifest_file="$cache_dir/manifest.json"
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
    echo "error: preparing the embedded NNUE network needs: ${missing[*]}. python3 is always required; curl or wget is only needed when downloading the network (pass NNUE_FILE=/path/to/net.nnue to skip the download)." >&2
    exit 1
  fi
  mkdir -p "$cache_dir"

  if [[ -n "${NNUE_FILE:-}" ]]; then
    if [[ ! -f "$NNUE_FILE" ]]; then
      echo "error: NNUE_FILE does not exist: $NNUE_FILE" >&2
      exit 1
    fi
    net_file="$NNUE_FILE"
    if [[ -n "$expected" && "$(nnue_sha256_file "$net_file")" != "$expected" ]]; then
      echo "error: NNUE_FILE SHA-256 does not match NNUE_SHA256" >&2
      exit 1
    fi
  else
    net_file="$cache_dir/arsenic.nnue"
    if [[ -z "$expected" ]]; then
      local manifest_tmp="$manifest_file.tmp.$$"
      rm -f "$manifest_tmp"
      if nnue_download "$manifest_url" "$manifest_tmp" 2>/dev/null; then
        mv "$manifest_tmp" "$manifest_file"
      else
        rm -f "$manifest_tmp"
        if [[ -s "$manifest_file" ]]; then
          echo "warning: couldn't refresh $manifest_url; using cached manifest" >&2
        elif [[ -f "$net_file" ]]; then
          echo "warning: couldn't fetch $manifest_url; verifying cached network against its own hash" >&2
          expected="$(nnue_sha256_file "$net_file")"
        else
          echo "error: couldn't fetch $manifest_url; set NNUE_SHA256=<sha256> or NNUE_FILE=/path/to/net.nnue" >&2
          exit 1
        fi
      fi
      if [[ -z "$expected" ]]; then
        expected="$(nnue_manifest_sha "$manifest_file")" || exit 1
      fi
    fi
    expected="$(printf '%s' "$expected" | tr 'A-F' 'a-f')"
    if [[ ! "$expected" =~ ^[0-9a-f]{64}$ ]]; then
      echo "error: NNUE SHA-256 must be 64 hex characters, got: $expected" >&2
      exit 1
    fi
    if [[ ! -f "$net_file" || "$(nnue_sha256_file "$net_file")" != "$expected" ]]; then
      local temporary="$net_file.tmp.$$"
      rm -f "$temporary"
      if ! nnue_download "$url" "$temporary"; then
        rm -f "$temporary"
        echo "error: failed to download NNUE network from $url" >&2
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
  if [[ -n "${NNUE_SHA256:-}" && "$actual" != "$expected" ]]; then
    echo "error: NNUE network SHA-256 $actual does not match NNUE_SHA256=$NNUE_SHA256" >&2
    exit 1
  fi
  if [[ -z "${NNUE_FILE:-}" && "$actual" != "$expected" ]]; then
    echo "error: cached NNUE network SHA-256 $actual does not match $expected" >&2
    exit 1
  fi

  local source_file="$cache_dir/embedded_network.cpp"
  local stamp_file="$cache_dir/embedded_network.sha256"
  if [[ ! -s "$source_file" || ! -f "$stamp_file" ||
        "$(cat "$stamp_file")" != "$actual" ]]; then
    python3 "$ROOT/buildstd/gen_embedded_nnue.py" \
      --input "$net_file" --output "$source_file" --sha256 "$actual" || exit 1
    printf '%s\n' "$actual" > "$stamp_file"
    echo "Embedded NNUE network $actual" >&2
  fi
  export TRIOXIDE_NNUE_SOURCE="$source_file"
}
