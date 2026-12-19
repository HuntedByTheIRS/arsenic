#!/usr/bin/bash
set -euo pipefail
: "${ROOT:?}" "${BUILD_DIR:?}"

src_root="$ROOT/libtrioxide"
obj_dir="$BUILD_DIR/libtrioxide/obj"
lib="$BUILD_DIR/libtrioxide/libtrioxide.a"

objs=()
check_objs=()
while IFS= read -r -d '' src; do
  rel="${src#"$src_root"/}"
  obj="$obj_dir/${rel%.cpp}.o"
  chk="$obj.chk"
  objs+=("$obj")
  check_objs+=("$chk")
  printf 'build %s: cxx %s\n' "$obj" "$src"
  printf '  extraflags =\n'
  printf 'build %s: cxxcheck %s\n' "$chk" "$src"
  printf '  extraflags =\n'
done < <(find "$src_root" -path "$src_root/tests" -prune -o -name '*.cpp' -type f -print0 | sort -z)

if [[ -n "${TRIOXIDE_NNUE_SOURCE:-}" && -f "$TRIOXIDE_NNUE_SOURCE" ]]; then
  obj="$obj_dir/nnue/embedded_network.o"
  objs+=("$obj")
  printf 'build %s: cxx %s\n' "$obj" "$TRIOXIDE_NNUE_SOURCE"
  printf '  extraflags =\n'
fi

printf 'build %s: ar %s\n' "$lib" "${objs[*]}"
printf '\nbuild libtrioxide: phony %s\n' "$lib"

test_deps=()
if [[ -d "$src_root/tests" ]]; then
  while IFS= read -r -d '' src; do
    name="$(basename "$src" .cpp)"
    obj="$obj_dir/tests/$name.o"
    chk="$obj.chk"
    bin="$BUILD_DIR/libtrioxide/tests/$name"
    check_objs+=("$chk")
    printf 'build %s: cxx %s\n' "$obj" "$src"
    printf '  extraflags =\n'
    printf 'build %s: cxxcheck %s\n' "$chk" "$src"
    printf '  extraflags =\n'
    printf 'build %s: link %s %s\n' "$bin" "$obj" "$lib"
    printf '  extraflags =\n'
    printf 'build run-libtrioxide-%s: run %s\n' "$name" "$bin"
    test_deps+=("run-libtrioxide-$name")
  done < <(find "$src_root/tests" -name '*.cpp' -type f -print0 | sort -z)
fi

if [[ ${#test_deps[@]} -eq 0 ]]; then
  test_deps=("$lib")
fi
if [[ ${#check_objs[@]} -eq 0 ]]; then
  check_objs=("$lib")
fi
printf 'build libtrioxide-test: phony %s\n' "${test_deps[*]}"
printf 'build libtrioxide-syntax-check: phony %s\n\n' "${check_objs[*]}"
