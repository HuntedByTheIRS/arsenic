#!/usr/bin/env python3
"""Top-level build driver: generate build/build.ninja and run Ninja."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from buildstd import jobs as jobs_module
from buildstd import net as net_module
from buildstd import nnue as nnue_module
from buildstd import pgo as pgo_module

VERSION = "0.6.3"
EXE = ".exe" if os.name == "nt" else ""


def main() -> int:
    build_dir = Path(os.environ.get("BUILD_DIR") or (ROOT / "build")).resolve()
    mode = "debug"
    cxx = os.environ.get("CXX") or "g++"
    constexpr_flags = ""

    try:
        probe = subprocess.run(
            [cxx, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            check=False,
        )
        first_line = probe.stdout.splitlines()[0] if probe.stdout else ""
    except OSError:
        first_line = ""
    if "clang" in first_line:
        constexpr_flags = "-fconstexpr-steps=200000000"
    elif "GCC" in first_line or "g++" in first_line:
        constexpr_flags = "-fconstexpr-ops-limit=200000000"

    extra_cxxflags = os.environ.get("EXTRA_CXXFLAGS", "")
    extra_ldflags = os.environ.get("EXTRA_LDFLAGS", "")

    jobs = jobs_module.JobsOptions()
    pgo = pgo_module.PgoOptions(clang="clang" in first_line)
    use_sanitizers = False
    use_native = False
    check_only = False
    run_tests = False
    do_clean = False
    do_net = False
    targets: list[str] = []

    for arg in sys.argv[1:]:
        if jobs.parse_flag(arg):
            continue
        if pgo.parse_flag(arg):
            continue
        if arg == "--release":
            mode = "release"
        elif arg == "--sanitizers":
            use_sanitizers = True
        elif arg == "--native":
            use_native = True
        elif arg == "--check":
            check_only = True
        elif arg == "test":
            run_tests = True
        elif arg == "clean":
            do_clean = True
        elif arg == "net":
            do_net = True
        elif arg in ("ratsbane", "arsenic", "datagen", "axcp", "scent", "tact"):
            targets.append(arg)
        else:
            print(
                "usage: build.py [--release] [--sanitizers] [--native] [--pgo] "
                "[--check] [test] [arsenic|ratsbane|datagen|axcp|scent|tact] "
                "[-jN|--jobs=N] [clean] [net]",
                file=sys.stderr,
            )
            print(f"unknown argument: {arg}", file=sys.stderr)
            return 2

    if do_clean:
        shutil.rmtree(build_dir, ignore_errors=True)
        return 0

    if do_net:
        return net_module.download_positions(ROOT, build_dir)

    if mode == "debug":
        mode_flags = "-O0 -g3 -DDEBUG"
    else:
        mode_flags = "-O3 -DNDEBUG"
    mode_flags = f"{mode_flags} {constexpr_flags}"

    base_feature_flags = ""
    if use_sanitizers:
        base_feature_flags += (
            " -fsanitize=address,undefined -fno-omit-frame-pointer"
        )
    if use_native:
        base_feature_flags += " -march=native"
    feature_flags = base_feature_flags

    os.environ["ROOT"] = str(ROOT)
    os.environ["BUILD_DIR"] = str(build_dir)
    os.environ["MODE"] = mode
    os.environ["CXX"] = cxx
    os.environ["EXTRA_CXXFLAGS"] = extra_cxxflags
    os.environ["EXTRA_LDFLAGS"] = extra_ldflags

    cxxflags = ""
    ldflags = ""

    def refresh_flags() -> None:
        nonlocal cxxflags, ldflags
        include = (ROOT / "libtrioxide" / "include").as_posix()
        build_info_flags = ""
        if use_sanitizers:
            build_info_flags += " -DTRIOXIDE_SANITIZERS=1"
        if use_native:
            build_info_flags += " -DTRIOXIDE_NATIVE=1"
        cxxflags = (
            f"-std=c++23 -Wall -Wextra -Wpedantic -I{include} {mode_flags} "
            f"{feature_flags}{build_info_flags} "
            f'-DTRIOXIDE_VERSION=\\"{VERSION}\\" {extra_cxxflags}'
        )
        ldflags = f"{feature_flags} {extra_ldflags}"
        os.environ["CXXFLAGS"] = cxxflags
        os.environ["LDFLAGS"] = ldflags

    build_dir.mkdir(parents=True, exist_ok=True)
    ninja_file = build_dir / "build.ninja"

    needs_nnue = False
    if run_tests or pgo.use_pgo:
        needs_nnue = True
    elif not check_only:
        if not targets:
            needs_nnue = True
        else:
            needs_nnue = any(target in ("arsenic", "datagen") for target in targets)
    if needs_nnue:
        nnue_module.prepare_nnue(ROOT, build_dir)

    def write_ninja() -> None:
        python_exe = Path(sys.executable).as_posix()
        archive_script = (ROOT / "buildstd" / "archive.py").as_posix()
        text = f"""cxx = {cxx}
cxxflags = {cxxflags}
ldflags = {ldflags}
python = "{python_exe}"

rule cxx
  command = $cxx $cxxflags $extraflags -MMD -MF $out.d -c $in -o $out
  depfile = $out.d
  deps = gcc
  description = CXX $in

rule cxxcheck
  command = $cxx $cxxflags $extraflags -Werror -fsyntax-only $in
  description = CHECK $in

rule ar
  command = $python "{archive_script}" $out $in
  description = AR $out

rule link
  command = $cxx $in $ldflags $extraflags -o $out
  description = LD $out

rule run
  command = $in
  description = RUN $in

"""
        env = os.environ.copy()
        for script in (
            ROOT / "libtrioxide" / "sub-build.py",
            ROOT / "engines" / "sub-build.py",
            ROOT / "tools" / "datagen" / "sub-build.py",
            ROOT / "axcp" / "sub-build.py",
            ROOT / "scent" / "sub-build.py",
            ROOT / "tact" / "sub-build.py",
        ):
            result = subprocess.run(
                [sys.executable, str(script)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                if result.stdout:
                    sys.stderr.write(result.stdout)
                if result.stderr:
                    sys.stderr.write(result.stderr)
                raise SystemExit(result.returncode)
            text += result.stdout

        text += (
            "\nbuild all: phony libtrioxide arsenic ratsbane datagen axcp scent tact\n"
            "build tests: phony libtrioxide-test engines-test datagen-test axcp-test scent-test tact-test\n"
            "build syntax-check: phony libtrioxide-syntax-check "
            "engines-syntax-check datagen-syntax-check axcp-syntax-check scent-syntax-check tact-syntax-check\n"
            "default all\n"
        )
        ninja_file.write_text(text, encoding="utf-8")

    ninja_args: list[str] = []
    jobs.add_ninja_args(ninja_args)
    if check_only:
        ninja_args.append("syntax-check")
    if run_tests:
        ninja_args.append("tests")
    if targets:
        ninja_args.extend(targets)
    if not ninja_args:
        ninja_args.append("all")

    if pgo.use_pgo and not check_only:
        pgo.prepare(build_dir)
        feature_flags = f"{base_feature_flags} {pgo.generate_flags()}"
        refresh_flags()
        write_ninja()

        stage1_args: list[str] = []
        jobs.add_ninja_args(stage1_args)
        stage1_args.append("all")
        result = subprocess.run(
            ["ninja", "-C", str(build_dir), "-f", "build.ninja", *stage1_args],
            check=False,
        )
        if result.returncode != 0:
            return result.returncode
        pgo.train(build_dir / "arsenic" / f"arsenic{EXE}")

        feature_flags = f"{base_feature_flags} {pgo.use_flags()}"
        refresh_flags()
        write_ninja()
        ninja_args.append("all")
    else:
        refresh_flags()
        write_ninja()

    compdb_path = build_dir / "compile_commands.json"
    with compdb_path.open("wb") as compdb:
        result = subprocess.run(
            ["ninja", "-C", str(build_dir), "-f", "build.ninja", "-t", "compdb", "cxx"],
            stdout=compdb,
            check=False,
        )
    if result.returncode != 0:
        return result.returncode

    return subprocess.call(
        ["ninja", "-C", str(build_dir), "-f", "build.ninja", *ninja_args]
    )


if __name__ == "__main__":
    raise SystemExit(main())
