#!/usr/bin/bash
# Job-count flag subsystem, sourced by build.sh.

JOBS=""

jobs_parse_flag() {
  local arg="$1"
  local value=""

  case "$arg" in
    --jobs=*) value="${arg#--jobs=}" ;;
    -j*) value="${arg#-j}" ;;
    *) return 1 ;;
  esac

  if [[ -z "$value" || ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "invalid job count: $arg (expected -jN or --jobs=N with N >= 1)" >&2
    exit 2
  fi

  JOBS="$value"
  return 0
}

jobs_add_ninja_arg() {
  local -n args_ref="$1"
  if [[ -n "$JOBS" ]]; then
    args_ref+=("-j" "$JOBS")
  fi
}
