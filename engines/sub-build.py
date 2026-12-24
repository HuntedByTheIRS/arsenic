#!/usr/bin/env python3
"""Emit Ninja rules for every engine and its tests."""

from __future__ import annotations

import os
from pathlib import Path

EXE = ".exe" if os.name == "nt" else ""


def main() -> int:
    root = Path(os.environ["ROOT"])
    build_dir = Path(os.environ["BUILD_DIR"])

    engines_root = root / "engines"
    engine_test_deps: list[str] = []
    engine_check_objs: list[str] = []
    lib = (build_dir / "libtrioxide" / "libtrioxide.a").as_posix()
    scent_lib = (build_dir / "scent" / "libscent.a").as_posix()

    engine_dirs = sorted(
        (
            path
            for path in engines_root.iterdir()
            if path.is_dir() and (path / "src").is_dir()
        ),
        key=lambda path: path.name,
    )
    for engine_dir in engine_dirs:
        name = engine_dir.name
        define = name.upper()
        obj_dir = build_dir / name / "obj"
        binary = (build_dir / name / f"{name}{EXE}").as_posix()
        extraflags = (
            f"-D{define} -I{(engine_dir / 'src').as_posix()} "
            f"-I{(engine_dir / 'include').as_posix()} "
            f"-I{(root / 'scent' / 'include').as_posix()}"
        )
        objs: list[str] = []

        sources = sorted(
            (
                path
                for path in (engine_dir / "src").rglob("*.cpp")
                if path.is_file()
            ),
            key=lambda path: path.as_posix(),
        )
        for src in sources:
            rel = src.relative_to(engine_dir).as_posix()
            obj = (obj_dir / (rel.removesuffix(".cpp") + ".o")).as_posix()
            chk = obj + ".chk"
            objs.append(obj)
            engine_check_objs.append(chk)
            print(f"build {obj}: cxx {src.as_posix()}")
            print(f"  extraflags = {extraflags}")
            print(f"build {chk}: cxxcheck {src.as_posix()}")
            print(f"  extraflags = {extraflags}")

        print(f"build {binary}: link {' '.join(objs)} {scent_lib} {lib}")
        print("  extraflags =")
        print(f"build {name}: phony {binary}")

        main_obj = (obj_dir / "src" / "main.o").as_posix()
        engine_test_objs = [obj for obj in objs if obj != main_obj]

        tests_root = engine_dir / "tests"
        if tests_root.is_dir():
            test_sources = sorted(
                (path for path in tests_root.rglob("*.cpp") if path.is_file()),
                key=lambda path: path.as_posix(),
            )
            for src in test_sources:
                tname = src.stem
                tobj = (obj_dir / "tests" / f"{tname}.o").as_posix()
                tchk = tobj + ".chk"
                tbin = (
                    build_dir / name / "tests" / f"{tname}{EXE}"
                ).as_posix()
                engine_check_objs.append(tchk)
                print(f"build {tobj}: cxx {src.as_posix()}")
                print(f"  extraflags = {extraflags}")
                print(f"build {tchk}: cxxcheck {src.as_posix()}")
                print(f"  extraflags = {extraflags}")
                print(
                    f"build {tbin}: link {tobj} {' '.join(engine_test_objs)} {scent_lib} {lib}"
                )
                print("  extraflags =")
                print(f"build run-{name}-{tname}: run {tbin}")
                engine_test_deps.append(f"run-{name}-{tname}")
        print()

    if not engine_test_deps:
        engine_test_deps = ["libtrioxide"]
    if not engine_check_objs:
        engine_check_objs = ["libtrioxide"]
    print(f"build engines-test: phony {' '.join(engine_test_deps)}")
    print(f"build engines-syntax-check: phony {' '.join(engine_check_objs)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
