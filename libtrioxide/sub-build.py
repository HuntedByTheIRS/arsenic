#!/usr/bin/env python3
"""Emit Ninja rules for libtrioxide and its tests."""

from __future__ import annotations

import os
from pathlib import Path

EXE = ".exe" if os.name == "nt" else ""


def main() -> int:
    root = Path(os.environ["ROOT"])
    build_dir = Path(os.environ["BUILD_DIR"])

    src_root = root / "libtrioxide"
    obj_dir = build_dir / "libtrioxide" / "obj"
    lib = build_dir / "libtrioxide" / "libtrioxide.a"

    objs: list[str] = []
    check_objs: list[str] = []

    sources = sorted(
        (
            path
            for path in src_root.rglob("*.cpp")
            if path.is_file() and path.relative_to(src_root).parts[0] != "tests"
        ),
        key=lambda path: path.as_posix(),
    )
    for src in sources:
        rel = src.relative_to(src_root).as_posix()
        obj = (obj_dir / (rel.removesuffix(".cpp") + ".o")).as_posix()
        chk = obj + ".chk"
        objs.append(obj)
        check_objs.append(chk)
        print(f"build {obj}: cxx {src.as_posix()}")
        print("  extraflags =")
        print(f"build {chk}: cxxcheck {src.as_posix()}")
        print("  extraflags =")

    nnue_source = os.environ.get("TRIOXIDE_NNUE_SOURCE", "")
    if nnue_source and Path(nnue_source).is_file():
        obj = (obj_dir / "nnue" / "embedded_network.o").as_posix()
        objs.append(obj)
        print(f"build {obj}: cxx {Path(nnue_source).as_posix()}")
        print("  extraflags =")

    print(f"build {lib.as_posix()}: ar {' '.join(objs)}")
    print(f"\nbuild libtrioxide: phony {lib.as_posix()}")

    test_deps: list[str] = []
    tests_root = src_root / "tests"
    if tests_root.is_dir():
        test_sources = sorted(
            (path for path in tests_root.rglob("*.cpp") if path.is_file()),
            key=lambda path: path.as_posix(),
        )
        for src in test_sources:
            name = src.stem
            obj = (obj_dir / "tests" / f"{name}.o").as_posix()
            chk = obj + ".chk"
            binary = (build_dir / "libtrioxide" / "tests" / f"{name}{EXE}").as_posix()
            check_objs.append(chk)
            print(f"build {obj}: cxx {src.as_posix()}")
            print("  extraflags =")
            print(f"build {chk}: cxxcheck {src.as_posix()}")
            print("  extraflags =")
            print(f"build {binary}: link {obj} {lib.as_posix()}")
            print("  extraflags =")
            print(f"build run-libtrioxide-{name}: run {binary}")
            test_deps.append(f"run-libtrioxide-{name}")

    if not test_deps:
        test_deps = [lib.as_posix()]
    if not check_objs:
        check_objs = [lib.as_posix()]
    print(f"build libtrioxide-test: phony {' '.join(test_deps)}")
    print(f"build libtrioxide-syntax-check: phony {' '.join(check_objs)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
