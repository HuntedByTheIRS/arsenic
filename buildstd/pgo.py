#!/usr/bin/env python3
"""Profile-guided optimization flag subsystem used by build.py."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_llvm_profdata() -> str | None:
    override = os.environ.get("LLVM_PROFDATA")
    if override:
        return override
    found = shutil.which("llvm-profdata")
    if found:
        return found
    cxx = os.environ.get("CXX") or "clang++"
    resolved = shutil.which(cxx)
    if resolved:
        adjacent = Path(resolved).resolve().with_name("llvm-profdata")
        if adjacent.is_file():
            return str(adjacent)
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["xcrun", "-f", "llvm-profdata"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                check=False,
            )
        except OSError:
            return None
        candidate = result.stdout.strip()
        if result.returncode == 0 and candidate:
            return candidate
    return None


class PgoOptions:
    def __init__(self, clang: bool = False) -> None:
        self.use_pgo = False
        self.profile_dir: Path | None = None
        self.clang = clang

    def parse_flag(self, arg: str) -> bool:
        if arg == "--pgo":
            self.use_pgo = True
            return True
        return False

    def prepare(self, build_dir: Path) -> None:
        self.profile_dir = (build_dir / "pgo-profile").resolve()
        shutil.rmtree(self.profile_dir, ignore_errors=True)
        self.profile_dir.mkdir(parents=True, exist_ok=True)

    def generate_flags(self) -> str:
        assert self.profile_dir is not None
        return f"-fprofile-generate={self.profile_dir.as_posix()}"

    def use_flags(self) -> str:
        assert self.profile_dir is not None
        profile = self.profile_dir.as_posix()
        if self.clang:
            return f"-fprofile-use={profile}"
        return f"-fprofile-use={profile} -fprofile-correction -Wno-missing-profile"

    def merge_clang_profile(self) -> None:
        assert self.profile_dir is not None
        raw_profiles = sorted(self.profile_dir.glob("*.profraw"))
        if not raw_profiles:
            raise SystemExit(
                f"error: no .profraw profiles found in {self.profile_dir}"
            )
        tool = find_llvm_profdata()
        if tool is None:
            raise SystemExit(
                "error: llvm-profdata not found; set LLVM_PROFDATA to its path"
            )
        output = self.profile_dir / "default.profdata"
        result = subprocess.run(
            [tool, "merge", "-o", str(output), *(str(p) for p in raw_profiles)],
            check=False,
        )
        if result.returncode != 0:
            raise SystemExit(result.returncode)

    def train(self, binary: Path) -> None:
        commands = "\n".join(
            [
                "bench 8",
                "position startpos",
                "go perft 6",
                "position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "go perft 5",
                "position fen r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
                "go perft 5",
                "quit",
            ]
        )
        result = subprocess.run(
            [str(binary)],
            input=commands + "\n",
            text=True,
            stdout=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode != 0:
            raise SystemExit(result.returncode)
        if self.clang:
            self.merge_clang_profile()
