#!/usr/bin/env python3
"""Emit Ninja rules for the native NNUE datagen tool and its tests."""

from __future__ import annotations

import os
from pathlib import Path

EXE = ".exe" if os.name == "nt" else ""


def main() -> int:
    root = Path(os.environ["ROOT"])
    build_dir = Path(os.environ["BUILD_DIR"])

    datagen_root = root / "tools" / "datagen"
    obj_dir = build_dir / "datagen" / "obj"
    binary = (build_dir / "datagen" / f"datagen{EXE}").as_posix()
    lib = (build_dir / "libtrioxide" / "libtrioxide.a").as_posix()
    scent_lib = (build_dir / "scent" / "libscent.a").as_posix()
    axcp_include = (root / "axcp" / "include").as_posix()
    axcp_lib = (build_dir / "axcp" / "libaxcp.a").as_posix()
    extraflags = (
        f"-I{(datagen_root / 'include').as_posix()} "
        f"-I{(datagen_root / 'src').as_posix()} "
        f"-I{axcp_include} "
        f"-I{(root / 'scent' / 'include').as_posix()}"
    )
    objs: list[str] = []
    tool_check_objs: list[str] = []
    tool_test_objs: list[str] = []

    sources = sorted(
        (
            path
            for path in (datagen_root / "src").rglob("*.cpp")
            if path.is_file()
        ),
        key=lambda path: path.as_posix(),
    )
    for src in sources:
        rel = src.relative_to(datagen_root).as_posix()
        obj = (obj_dir / (rel.removesuffix(".cpp") + ".o")).as_posix()
        chk = obj + ".chk"
        objs.append(obj)
        tool_check_objs.append(chk)
        if obj != (obj_dir / "src" / "main.o").as_posix():
            tool_test_objs.append(obj)
        print(f"build {obj}: cxx {src.as_posix()}")
        print(f"  extraflags = {extraflags}")
        print(f"build {chk}: cxxcheck {src.as_posix()}")
        print(f"  extraflags = {extraflags}")

    print(f"build {binary}: link {' '.join(objs)} {scent_lib} {axcp_lib} {lib}")
    print("  extraflags =")
    print(f"build datagen: phony {binary}")

    datagen_test_deps: list[str] = []
    tests_root = datagen_root / "tests"
    if tests_root.is_dir():
        test_sources = sorted(
            (path for path in tests_root.rglob("*.cpp") if path.is_file()),
            key=lambda path: path.as_posix(),
        )
        for src in test_sources:
            name = src.stem
            tobj = (obj_dir / "tests" / f"{name}.o").as_posix()
            tchk = tobj + ".chk"
            tbin = (build_dir / "datagen" / "tests" / f"{name}{EXE}").as_posix()
            tool_check_objs.append(tchk)
            print(f"build {tobj}: cxx {src.as_posix()}")
            print(f"  extraflags = {extraflags}")
            print(f"build {tchk}: cxxcheck {src.as_posix()}")
            print(f"  extraflags = {extraflags}")
            print(
                f"build {tbin}: link {tobj} {' '.join(tool_test_objs)} "
                f"{scent_lib} {axcp_lib} {lib}"
            )
            print("  extraflags =")
            print(f"build run-datagen-{name}: run {tbin} | {binary}")
            datagen_test_deps.append(f"run-datagen-{name}")

    if not datagen_test_deps:
        datagen_test_deps = [binary]
    if not tool_check_objs:
        tool_check_objs = [binary]
    print(f"build datagen-test: phony {' '.join(datagen_test_deps)}")
    print(f"build datagen-syntax-check: phony {' '.join(tool_check_objs)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
