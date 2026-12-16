#!/usr/bin/bash
set -euo pipefail
: "${ROOT:?}" "${BUILD_DIR:?}"

engines_root="$ROOT/engines"
engine_test_deps=()
engine_check_objs=()

for engine_dir in "$engines_root"/*/; do
  [[ -d "$engine_dir/src" ]] || continue
  engine_dir="${engine_dir%/}"
  name="$(basename "$engine_dir")"
  define="$(printf '%s' "$name" | tr '[:lower:]' '[:upper:]')"
  obj_dir="$BUILD_DIR/$name/obj"
  bin="$BUILD_DIR/$name/$name"
  objs=()

  while IFS= read -r -d '' src; do
    rel="${src#"$engine_dir"/}"
    obj="$obj_dir/${rel%.cpp}.o"
    chk="$obj.chk"
    objs+=("$obj")
    engine_check_objs+=("$chk")
    printf 'build %s: cxx %s\n' "$obj" "$src"
    printf '  extraflags = -D%s -I%s -I%s\n' "$define" "$engine_dir/src" "$engine_dir/include"
    printf 'build %s: cxxcheck %s\n' "$chk" "$src"
    printf '  extraflags = -D%s -I%s -I%s\n' "$define" "$engine_dir/src" "$engine_dir/include"
  done < <(find "$engine_dir/src" -name '*.cpp' -type f -print0 | sort -z)

  printf 'build %s: link %s %s\n' "$bin" "${objs[*]}" "$BUILD_DIR/libtrioxide/libtrioxide.a"
  printf '  extraflags =\n'
  printf 'build %s: phony %s\n' "$name" "$bin"

  engine_test_objs=()
  for obj in "${objs[@]}"; do
    [[ "$obj" == "$obj_dir/src/main.o" ]] || engine_test_objs+=("$obj")
  done

  if [[ -d "$engine_dir/tests" ]]; then
    while IFS= read -r -d '' src; do
      tname="$(basename "$src" .cpp)"
      tobj="$obj_dir/tests/$tname.o"
      tchk="$tobj.chk"
      tbin="$BUILD_DIR/$name/tests/$tname"
      engine_check_objs+=("$tchk")
      printf 'build %s: cxx %s\n' "$tobj" "$src"
      printf '  extraflags = -D%s -I%s -I%s\n' "$define" "$engine_dir/src" "$engine_dir/include"
      printf 'build %s: cxxcheck %s\n' "$tchk" "$src"
      printf '  extraflags = -D%s -I%s -I%s\n' "$define" "$engine_dir/src" "$engine_dir/include"
      printf 'build %s: link %s %s %s\n' "$tbin" "$tobj" "${engine_test_objs[*]}" "$BUILD_DIR/libtrioxide/libtrioxide.a"
      printf '  extraflags =\n'
      printf 'build run-%s-%s: run %s\n' "$name" "$tname" "$tbin"
      engine_test_deps+=("run-$name-$tname")
    done < <(find "$engine_dir/tests" -name '*.cpp' -type f -print0 | sort -z)
  fi
  printf '\n'
done

if [[ ${#engine_test_deps[@]} -eq 0 ]]; then
  engine_test_deps=("libtrioxide")
fi
if [[ ${#engine_check_objs[@]} -eq 0 ]]; then
  engine_check_objs=("libtrioxide")
fi
printf 'build engines-test: phony %s\n' "${engine_test_deps[*]}"
printf 'build engines-syntax-check: phony %s\n\n' "${engine_check_objs[*]}"
