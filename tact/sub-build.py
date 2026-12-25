#!/usr/bin/env python3
"""Emit Ninja rules for the TACT evaluator library, CLI, and tests."""

from __future__ import annotations

import os
from pathlib import Path

EXE = ".exe" if os.name == "nt" else ""


def main() -> int:
    root = Path(os.environ["ROOT"])
    build_dir = Path(os.environ["BUILD_DIR"])

    tact_root = root / "tact"
    obj_dir = build_dir / "tact" / "obj"
    library = (build_dir / "tact" / "libtact.a").as_posix()
    binary = (build_dir / "tact" / f"tact{EXE}").as_posix()
    libtrioxide = (build_dir / "libtrioxide" / "libtrioxide.a").as_posix()
    extraflags = f"-I{(tact_root / 'include').as_posix()}"
    check_objs: list[str] = []
    library_objs: list[str] = []
    main_obj = ""

    sources = sorted(
        (path for path in (tact_root / "src").rglob("*.cpp") if path.is_file()),
        key=lambda path: path.as_posix(),
    )
    for src in sources:
        rel = src.relative_to(tact_root).as_posix()
        obj = (obj_dir / (rel.removesuffix(".cpp") + ".o")).as_posix()
        chk = obj + ".chk"
        check_objs.append(chk)
        if src.name == "main.cpp":
            main_obj = obj
        else:
            library_objs.append(obj)
        print(f"build {obj}: cxx {src.as_posix()}")
        print(f"  extraflags = {extraflags}")
        print(f"build {chk}: cxxcheck {src.as_posix()}")
        print(f"  extraflags = {extraflags}")

    print(f"build {library}: ar {' '.join(library_objs)}")
    print(f"build {binary}: link {main_obj} {library} {libtrioxide}")
    print("  extraflags =")
    print(f"build tact: phony {binary}")

    test_deps: list[str] = []
    tests_root = tact_root / "tests"
    if tests_root.is_dir():
        test_sources = sorted(
            (path for path in tests_root.rglob("*.cpp") if path.is_file()),
            key=lambda path: path.as_posix(),
        )
        for src in test_sources:
            name = src.stem
            obj = (obj_dir / "tests" / f"{name}.o").as_posix()
            chk = obj + ".chk"
            test_binary = (build_dir / "tact" / "tests" / f"{name}{EXE}").as_posix()
            print(f"build {obj}: cxx {src.as_posix()}")
            print(f"  extraflags = {extraflags}")
            print(f"build {chk}: cxxcheck {src.as_posix()}")
            print(f"  extraflags = {extraflags}")
            print(f"build {test_binary}: link {obj} {library} {libtrioxide}")
            print("  extraflags =")
            print(f"build run-tact-{name}: run {test_binary}")
            check_objs.append(chk)
            test_deps.append(f"run-tact-{name}")
        parity_script = tests_root / "schema_parity.py"
        if parity_script.is_file():
            print("rule tact_schema_parity")
            print(f'  command = $python "$in" "{binary}"')
            print("  description = RUN $in")
            print(
                f"build run-tact-schema_parity: tact_schema_parity "
                f"{parity_script.as_posix()} | {binary}"
            )
            test_deps.append("run-tact-schema_parity")
        cli_script = tests_root / "cli_test.py"
        if cli_script.is_file():
            print("rule tact_cli_test")
            print(f'  command = $python "$in" "{binary}"')
            print("  description = RUN $in")
            print(
                f"build run-tact-cli_test: tact_cli_test "
                f"{cli_script.as_posix()} | {binary}"
            )
            test_deps.append("run-tact-cli_test")
        golden_script = tests_root / "golden_test.py"
        if golden_script.is_file():
            print("rule tact_golden_test")
            print(f'  command = $python "$in" "{binary}"')
            print("  description = RUN $in")
            print(
                f"build run-tact-golden_test: tact_golden_test "
                f"{golden_script.as_posix()} | {binary}"
            )
            test_deps.append("run-tact-golden_test")

    if not test_deps:
        test_deps = [binary]
    if not check_objs:
        check_objs = [binary]
    print(f"build tact-test: phony {' '.join(test_deps)}")
    print(f"build tact-syntax-check: phony {' '.join(check_objs)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
