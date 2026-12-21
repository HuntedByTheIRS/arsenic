#!/usr/bin/bash
set -euo pipefail
: "${ROOT:?}" "${BUILD_DIR:?}"

datagen_root="$ROOT/tools/datagen"
obj_dir="$BUILD_DIR/datagen/obj"
bin="$BUILD_DIR/datagen/datagen"
objs=()
tool_check_objs=()
tool_test_objs=()

while IFS= read -r -d '' src; do
  rel="${src#"$datagen_root"/}"
  obj="$obj_dir/${rel%.cpp}.o"
  chk="$obj.chk"
  objs+=("$obj")
  tool_check_objs+=("$chk")
  if [[ "$obj" != "$obj_dir/src/main.o" ]]; then
    tool_test_objs+=("$obj")
  fi
  printf 'build %s: cxx %s\n' "$obj" "$src"
  printf '  extraflags = -I%s -I%s\n' "$datagen_root/include" "$datagen_root/src"
  printf 'build %s: cxxcheck %s\n' "$chk" "$src"
  printf '  extraflags = -I%s -I%s\n' "$datagen_root/include" "$datagen_root/src"
done < <(find "$datagen_root/src" -name '*.cpp' -type f -print0 | sort -z)

printf 'build %s: link %s %s\n' "$bin" "${objs[*]}" "$BUILD_DIR/libtrioxide/libtrioxide.a"
printf '  extraflags =\n'
printf 'build datagen: phony %s\n' "$bin"

datagen_test_deps=()
if [[ -d "$datagen_root/tests" ]]; then
  while IFS= read -r -d '' src; do
    name="$(basename "$src" .cpp)"
    tobj="$obj_dir/tests/$name.o"
    tchk="$tobj.chk"
    tbin="$BUILD_DIR/datagen/tests/$name"
    tool_check_objs+=("$tchk")
    printf 'build %s: cxx %s\n' "$tobj" "$src"
    printf '  extraflags = -I%s -I%s\n' "$datagen_root/include" "$datagen_root/src"
    printf 'build %s: cxxcheck %s\n' "$tchk" "$src"
    printf '  extraflags = -I%s -I%s\n' "$datagen_root/include" "$datagen_root/src"
    printf 'build %s: link %s %s %s\n' "$tbin" "$tobj" "${tool_test_objs[*]}" "$BUILD_DIR/libtrioxide/libtrioxide.a"
    printf '  extraflags =\n'
    printf 'build run-datagen-%s: run %s\n' "$name" "$tbin"
    datagen_test_deps+=("run-datagen-$name")
  done < <(find "$datagen_root/tests" -name '*.cpp' -type f -print0 | sort -z)
fi

if [[ ${#datagen_test_deps[@]} -eq 0 ]]; then
  datagen_test_deps=("$bin")
fi
if [[ ${#tool_check_objs[@]} -eq 0 ]]; then
  tool_check_objs=("$bin")
fi
printf 'build datagen-test: phony %s\n' "${datagen_test_deps[*]}"
printf 'build datagen-syntax-check: phony %s\n\n' "${tool_check_objs[*]}"
