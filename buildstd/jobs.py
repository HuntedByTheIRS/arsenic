#!/usr/bin/env python3
"""Job-count flag subsystem used by build.py."""

from __future__ import annotations

import re
import sys


class JobsOptions:
    def __init__(self) -> None:
        self.jobs = ""

    def parse_flag(self, arg: str) -> bool:
        if arg.startswith("--jobs="):
            value = arg[len("--jobs=") :]
        elif arg.startswith("-j"):
            value = arg[2:]
        else:
            return False

        if not re.fullmatch(r"[1-9][0-9]*", value):
            print(
                f"invalid job count: {arg} (expected -jN or --jobs=N with N >= 1)",
                file=sys.stderr,
            )
            raise SystemExit(2)

        self.jobs = value
        return True

    def add_ninja_args(self, args: list[str]) -> None:
        if self.jobs:
            args.extend(["-j", self.jobs])
