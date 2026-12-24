#!/usr/bin/env python3
"""Emit Ninja rules for the SCENT evaluator library, CLI, and tests."""

from __future__ import annotations

import os
from pathlib import Path

EXE = ".exe" if os.name == "nt" else ""


def main() -> int:
    root = Path(os.environ["ROOT"])
    build_dir = Path(os.environ["BUILD_DIR"])

    scent_root = root / "scent"
    obj_dir = build_dir / "scent" / "obj"
    library = (build_dir / "scent" / "libscent.a").as_posix()
    binary = (build_dir / "scent" / f"scent{EXE}").as_posix()
    libtrioxide = (build_dir / "libtrioxide" / "libtrioxide.a").as_posix()
    extraflags = f"-I{(scent_root / 'include').as_posix()}"
    check_objs: list[str] = []
    library_objs: list[str] = []
    main_obj = ""

    sources = sorted(
        (path for path in (scent_root / "src").rglob("*.cpp") if path.is_file()),
        key=lambda path: path.as_posix(),
    )
    for src in sources:
        rel = src.relative_to(scent_root).as_posix()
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
    print(f"build scent: phony {binary}")

    test_deps: list[str] = []
    tests_root = scent_root / "tests"
    if tests_root.is_dir():
        test_sources = sorted(
            (path for path in tests_root.rglob("*.cpp") if path.is_file()),
            key=lambda path: path.as_posix(),
        )
        for src in test_sources:
            name = src.stem
            obj = (obj_dir / "tests" / f"{name}.o").as_posix()
            chk = obj + ".chk"
            test_binary = (build_dir / "scent" / "tests" / f"{name}{EXE}").as_posix()
            print(f"build {obj}: cxx {src.as_posix()}")
            print(f"  extraflags = {extraflags}")
            print(f"build {chk}: cxxcheck {src.as_posix()}")
            print(f"  extraflags = {extraflags}")
            print(f"build {test_binary}: link {obj} {library} {libtrioxide}")
            print("  extraflags =")
            print(f"build run-scent-{name}: run {test_binary}")
            check_objs.append(chk)
            test_deps.append(f"run-scent-{name}")
        parity_script = tests_root / "schema_parity.py"
        if parity_script.is_file():
            print("rule scent_schema_parity")
            print("  command = $python \"$in\"")
            print("  description = RUN $in")
            print(
                f"build run-scent-schema_parity: scent_schema_parity "
                f"{parity_script.as_posix()} | {binary}"
            )
            test_deps.append("run-scent-schema_parity")
        drift_test = tests_root / "drift_gate_test.py"
        if drift_test.is_file():
            print("rule scent_drift_gate_test")
            print("  command = $python \"$in\"")
            print("  description = RUN $in")
            print(
                f"build run-scent-drift_gate_test: scent_drift_gate_test "
                f"{drift_test.as_posix()}"
            )
            test_deps.append("run-scent-drift_gate_test")

    if not test_deps:
        test_deps = [binary]
    if not check_objs:
        check_objs = [binary]
    print(f"build scent-test: phony {' '.join(test_deps)}")
    print(f"build scent-syntax-check: phony {' '.join(check_objs)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
