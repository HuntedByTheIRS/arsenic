#!/usr/bin/env python3
"""Emit Ninja rules for the ARSP library, CLI, and tests."""

from __future__ import annotations

import os
from pathlib import Path

EXE = ".exe" if os.name == "nt" else ""


def main() -> int:
    root = Path(os.environ["ROOT"])
    build_dir = Path(os.environ["BUILD_DIR"])

    arsp_root = root / "arsp"
    obj_dir = build_dir / "arsp" / "obj"
    library = (build_dir / "arsp" / "libarsp.a").as_posix()
    binary = (build_dir / "arsp" / f"arsp{EXE}").as_posix()
    libtrioxide = (build_dir / "libtrioxide" / "libtrioxide.a").as_posix()
    extraflags = f"-I{(arsp_root / 'include').as_posix()}"
    check_objs: list[str] = []
    library_objs: list[str] = []
    main_obj = ""

    sources = sorted(
        (path for path in (arsp_root / "src").rglob("*.cpp") if path.is_file()),
        key=lambda path: path.as_posix(),
    )
    for src in sources:
        rel = src.relative_to(arsp_root).as_posix()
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
    print(f"build arsp: phony {binary}")

    test_deps: list[str] = []
    tests_root = arsp_root / "tests"
    if tests_root.is_dir():
        test_sources = sorted(
            (path for path in tests_root.rglob("*.cpp") if path.is_file()),
            key=lambda path: path.as_posix(),
        )
        for src in test_sources:
            name = src.stem
            obj = (obj_dir / "tests" / f"{name}.o").as_posix()
            chk = obj + ".chk"
            test_binary = (build_dir / "arsp" / "tests" / f"{name}{EXE}").as_posix()
            print(f"build {obj}: cxx {src.as_posix()}")
            print(f"  extraflags = {extraflags}")
            print(f"build {chk}: cxxcheck {src.as_posix()}")
            print(f"  extraflags = {extraflags}")
            print(f"build {test_binary}: link {obj} {library} {libtrioxide}")
            print("  extraflags =")
            print(f"build run-arsp-{name}: run {test_binary} | {binary}")
            check_objs.append(chk)
            test_deps.append(f"run-arsp-{name}")

    if not test_deps:
        test_deps = [binary]
    if not check_objs:
        check_objs = [binary]
    print(f"build arsp-test: phony {' '.join(test_deps)}")
    print(f"build arsp-syntax-check: phony {' '.join(check_objs)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
