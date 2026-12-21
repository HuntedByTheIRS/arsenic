#!/usr/bin/bash
set -euo pipefail

VERSION="0.4.8"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
MODE="debug"
CXX="${CXX:-g++}"
constexpr_flags=""
if compiler_version="$("$CXX" --version 2>&1 | head -n 1)"; then
  case "$compiler_version" in
    *clang*) constexpr_flags="-fconstexpr-steps=200000000" ;;
    *GCC*|*g++*) constexpr_flags="-fconstexpr-ops-limit=200000000" ;;
  esac
fi
EXTRA_CXXFLAGS="${EXTRA_CXXFLAGS:-}"
EXTRA_LDFLAGS="${EXTRA_LDFLAGS:-}"

source "$ROOT/buildstd/jobs.sh"
source "$ROOT/buildstd/pgo.sh"
source "$ROOT/buildstd/nnue.sh"
source "$ROOT/buildstd/net.sh"

use_sanitizers=0
use_native=0
check_only=0
run_tests=0
do_clean=0
do_net=0
targets=()

for arg in "$@"; do
  if jobs_parse_flag "$arg"; then
    continue
  fi
  if pgo_parse_flag "$arg"; then
    continue
  fi
  case "$arg" in
    --release) MODE="release" ;;
    --sanitizers) use_sanitizers=1 ;;
    --native) use_native=1 ;;
    --check) check_only=1 ;;
    test) run_tests=1 ;;
    clean) do_clean=1 ;;
    net) do_net=1 ;;
    ratsbane|arsenic|datagen) targets+=("$arg") ;;
    *)
      echo "usage: ./build.sh [--release] [--sanitizers] [--native] [--pgo] [--check] [test] [arsenic|ratsbane|datagen] [-jN|--jobs=N] [clean] [net]" >&2
      echo "unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

if [[ $do_clean -eq 1 ]]; then
  rm -rf "$BUILD_DIR"
  exit 0
fi

if [[ $do_net -eq 1 ]]; then
  net_download_positions
  exit $?
fi

case "$MODE" in
  debug) mode_flags="-O0 -g3 -DDEBUG" ;;
  release) mode_flags="-O3 -DNDEBUG" ;;
esac
mode_flags="$mode_flags $constexpr_flags"

base_feature_flags=""
if [[ $use_sanitizers -eq 1 ]]; then
  base_feature_flags="$base_feature_flags -fsanitize=address,undefined -fno-omit-frame-pointer"
fi
if [[ $use_native -eq 1 ]]; then
  base_feature_flags="$base_feature_flags -march=native"
fi
feature_flags="$base_feature_flags"

export ROOT BUILD_DIR MODE CXX EXTRA_CXXFLAGS EXTRA_LDFLAGS

refresh_flags() {
  CXXFLAGS="-std=c++23 -Wall -Wextra -Wpedantic -I$ROOT/libtrioxide/include $mode_flags $feature_flags -DTRIOXIDE_VERSION=\\\"$VERSION\\\" $EXTRA_CXXFLAGS"
  LDFLAGS="$feature_flags $EXTRA_LDFLAGS"
  export CXXFLAGS LDFLAGS
}

mkdir -p "$BUILD_DIR"
ninja_file="$BUILD_DIR/build.ninja"

needs_nnue=0
if [[ $run_tests -eq 1 || $use_pgo -eq 1 ]]; then
  needs_nnue=1
elif [[ $check_only -eq 0 ]]; then
  if [[ ${#targets[@]} -eq 0 ]]; then
    needs_nnue=1
  else
    for target in "${targets[@]}"; do
      if [[ "$target" == "arsenic" || "$target" == "datagen" ]]; then
        needs_nnue=1
      fi
    done
  fi
fi
if [[ $needs_nnue -eq 1 ]]; then
  prepare_nnue
fi

write_ninja() {
  cat > "$ninja_file" <<EOF
cxx = $CXX
cxxflags = $CXXFLAGS
ldflags = $LDFLAGS

rule cxx
  command = \$cxx \$cxxflags \$extraflags -MMD -MF \$out.d -c \$in -o \$out
  depfile = \$out.d
  deps = gcc
  description = CXX \$in

rule cxxcheck
  command = \$cxx \$cxxflags \$extraflags -Werror -fsyntax-only \$in
  description = CHECK \$in

rule ar
  command = rm -f \$out && ar rcs \$out \$in
  description = AR \$out

rule link
  command = \$cxx \$in \$ldflags \$extraflags -o \$out
  description = LD \$out

rule run
  command = \$in
  description = RUN \$in

EOF

  "$ROOT/libtrioxide/sub-build.sh" >> "$ninja_file"
  "$ROOT/engines/sub-build.sh" >> "$ninja_file"
  "$ROOT/tools/datagen/sub-build.sh" >> "$ninja_file"

  cat >> "$ninja_file" <<EOF

build all: phony libtrioxide arsenic ratsbane datagen
build tests: phony libtrioxide-test engines-test datagen-test
build syntax-check: phony libtrioxide-syntax-check engines-syntax-check datagen-syntax-check
default all
EOF
}

ninja_args=()
jobs_add_ninja_arg ninja_args
if [[ $check_only -eq 1 ]]; then
  ninja_args+=("syntax-check")
fi
if [[ $run_tests -eq 1 ]]; then
  ninja_args+=("tests")
fi
if [[ ${#targets[@]} -gt 0 ]]; then
  ninja_args+=("${targets[@]}")
fi
if [[ ${#ninja_args[@]} -eq 0 ]]; then
  ninja_args+=("all")
fi

if [[ $use_pgo -eq 1 && $check_only -eq 0 ]]; then
  pgo_prepare "$BUILD_DIR"
  feature_flags="$base_feature_flags $(pgo_generate_flags)"
  refresh_flags
  write_ninja

  stage1_args=()
  jobs_add_ninja_arg stage1_args
  stage1_args+=("all")
  ninja -C "$BUILD_DIR" -f build.ninja "${stage1_args[@]}"
  pgo_train "$BUILD_DIR/arsenic/arsenic"

  feature_flags="$base_feature_flags $(pgo_use_flags)"
  refresh_flags
  write_ninja
  ninja_args+=("all")
else
  refresh_flags
  write_ninja
fi

ninja -C "$BUILD_DIR" -f build.ninja -t compdb cxx > "$BUILD_DIR/compile_commands.json"

exec ninja -C "$BUILD_DIR" -f build.ninja "${ninja_args[@]}"
