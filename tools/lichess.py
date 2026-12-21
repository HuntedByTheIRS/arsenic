#!/usr/bin/env python3
"""Set up lichess-bot, configure it for an engine, and run the bot."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ".exe" if os.name == "nt" else ""
BOT_DIR = Path(
    os.environ.get("LICHESS_BOT_DIR") or (ROOT / "tools" / "lichess-bot")
)
CONFIG = Path(
    os.environ.get("LICHESS_BOT_CONFIG") or (ROOT / "tools" / "lichess-config.yml")
)
BOOK_PATH = os.environ.get("LICHESS_BOOK", str(ROOT / "tools" / "arsenic_book.bin"))
TABLEBASE = os.environ.get("LICHESS_TABLEBASE", "1")


def usage() -> None:
    print(
        "usage: tools/lichess.py [--bot=arsenic|ratsbane] [arsenic|ratsbane] [--config PATH] [--setup] [--setup-bot]"
    )
    print()
    print(
        "Downloads lichess-bot, installs its Python dependencies, points it at the"
    )
    print(
        "chosen engine, and runs the bot. LICHESS_API_KEY must be set in the environment."
    )
    print(
        "  --config PATH use an existing lichess-bot config instead of generating one"
    )
    print(
        "                (LICHESS_API_KEY is not required unless --setup-bot is used)"
    )
    print(
        "  --setup       prepare everything and write the config, but do not connect"
    )
    print(
        "  --setup-bot   upgrade the Lichess account to a bot account, with confirmation"
    )
    print(
        "LICHESS_BOOK overrides the opening book path; set it to an empty string to disable the book."
    )
    print(
        "LICHESS_TABLEBASE=0 disables Lichess endgame tablebase probing (enabled by default)."
    )
    print(
        "LICHESS_MOVE_OVERHEAD sets lichess-bot's clock reserve in milliseconds (default 200)."
    )
    print(
        "LICHESS_PONDER=0 disables pondering on the opponent's clock (enabled by default)."
    )


def select_bot(value: str) -> str:
    if value in ("arsenic", "ratsbane"):
        return value
    print(f"invalid bot: {value} (expected arsenic or ratsbane)", file=sys.stderr)
    usage()
    raise SystemExit(2)


def is_executable(path: Path) -> bool:
    return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))


def run_checked(command: list[str], cwd: Path | None = None) -> None:
    result = subprocess.run(command, cwd=str(cwd) if cwd else None, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def write_config(
    default_path: Path,
    config_path: Path,
    token: str,
    engine_dir: Path,
    engine_name: str,
    hash_mb: str,
    threads: str,
    book_path: str,
    tablebase: str,
    move_overhead: str,
    ponder: str,
) -> None:
    text = default_path.read_text(encoding="utf-8")

    def replace_once(pattern: str, replacement: str) -> None:
        nonlocal text
        new_text, count = re.subn(
            pattern, lambda _match: replacement, text, count=1, flags=re.MULTILINE
        )
        if count != 1:
            raise SystemExit(f"config template line not found: {pattern}")
        text = new_text

    replace_once(r"^token:.*$", f"token: {json.dumps(token)}")
    replace_once(r"^  dir:.*$", f"  dir: {json.dumps(engine_dir.as_posix())}")
    replace_once(r"^  name:.*$", f"  name: {json.dumps(engine_name)}")
    book_options = ""
    if book_path:
        book_options = f", OwnBook: true, BookFile: {json.dumps(book_path)}"
    tablebase_options = ""
    if tablebase != "0":
        tablebase_options = ", UseTablebase: true"
    replace_once(
        r"^  uci_options:[^\n]*\n(?:    [^\n]*\n)+",
        f"  uci_options: {{Hash: {hash_mb}, Threads: {threads}{book_options}{tablebase_options}}}\n",
    )
    replace_once(
        r"^  ponder:.*$", "  ponder: " + ("true" if ponder != "0" else "false")
    )
    replace_once(r"^move_overhead:.*$", f"move_overhead: {move_overhead}")
    config_path.write_text(text, encoding="utf-8")
    try:
        os.chmod(config_path, 0o600)
    except OSError:
        pass


def fetch_account(token: str) -> tuple[str, str]:
    request = urllib.request.Request(
        "https://lichess.org/api/account",
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        if error.code == 401:
            raise SystemExit("error: LICHESS_API_KEY was rejected by lichess") from error
        raise SystemExit(
            f"error: checking the account failed with HTTP {error.code}"
        ) from error
    except (urllib.error.URLError, OSError) as error:
        raise SystemExit(f"error: could not contact lichess: {error}") from error
    account = json.loads(body)
    return (
        account.get("username") or "unknown",
        account.get("title") or "",
    )


def upgrade_account(token: str, username: str) -> None:
    request = urllib.request.Request(
        "https://lichess.org/api/bot/account/upgrade",
        headers={"Authorization": f"Bearer {token}"},
        data=b"",
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace").strip()
        suffix = f": {detail}" if detail else ""
        raise SystemExit(
            f"error: bot account upgrade failed with HTTP {error.code}{suffix}"
        ) from error
    except (urllib.error.URLError, OSError) as error:
        raise SystemExit(f"error: could not contact lichess: {error}") from error
    print(f"Upgraded {username} to a Lichess bot account.")


def main() -> int:
    engine = "arsenic"
    setup_only = False
    setup_bot = False
    config_override: Path | None = None

    args = sys.argv[1:]
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg in ("arsenic", "ratsbane"):
            engine = arg
        elif arg.startswith("--bot="):
            engine = select_bot(arg[len("--bot=") :])
        elif arg == "--bot":
            if index >= len(args):
                print("--bot requires a value: arsenic or ratsbane", file=sys.stderr)
                usage()
                return 2
            engine = select_bot(args[index])
            index += 1
        elif arg.startswith("--config="):
            value = arg[len("--config=") :]
            if not value:
                print("--config requires a path", file=sys.stderr)
                usage()
                return 2
            config_override = Path(value)
        elif arg == "--config":
            if index >= len(args):
                print("--config requires a path", file=sys.stderr)
                usage()
                return 2
            config_override = Path(args[index])
            index += 1
        elif arg == "--setup":
            setup_only = True
        elif arg == "--setup-bot":
            setup_bot = True
        elif arg in ("-h", "--help"):
            usage()
            return 0
        else:
            print(f"unknown argument: {arg}", file=sys.stderr)
            usage()
            return 2

    config_path = CONFIG
    if config_override is not None:
        config_path = config_override.expanduser().resolve()
        if not config_path.is_file():
            print(f"error: config file not found: {config_path}", file=sys.stderr)
            return 1

    token = os.environ.get("LICHESS_API_KEY", "")
    if not token:
        if config_override is None:
            print("error: LICHESS_API_KEY is not set", file=sys.stderr)
            print(
                "create a token at https://lichess.org/account/oauth/token and export LICHESS_API_KEY",
                file=sys.stderr,
            )
            return 1
        if setup_bot:
            print(
                "error: LICHESS_API_KEY is not set, and --setup-bot needs it",
                file=sys.stderr,
            )
            return 1

    if not BOT_DIR.is_dir():
        BOT_DIR.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading lichess-bot into {BOT_DIR}")
        run_checked(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/lichess-bot-devs/lichess-bot.git",
                str(BOT_DIR),
            ]
        )

    engine_bin = ROOT / "build" / engine / f"{engine}{EXE}"
    if not is_executable(engine_bin):
        print(f"building {engine} release binary")
        run_checked(
            [sys.executable, str(ROOT / "build.py"), "--release", engine]
        )

    venv = BOT_DIR / ".venv"
    venv_python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not is_executable(venv_python):
        print(f"creating Python environment in {venv}")
        if shutil.which("uv"):
            run_checked(["uv", "venv", str(venv)])
        else:
            run_checked([sys.executable, "-m", "venv", str(venv)])

    requirements = BOT_DIR / "requirements.txt"
    stamp = venv / ".deps-installed"
    needs_install = not stamp.is_file() or (
        requirements.is_file()
        and requirements.stat().st_mtime > stamp.stat().st_mtime
    )
    if needs_install:
        print("installing lichess-bot dependencies")
        if shutil.which("uv"):
            run_checked(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(venv_python),
                    "-r",
                    str(requirements),
                ]
            )
        else:
            run_checked(
                [str(venv_python), "-m", "pip", "install", "-r", str(requirements)]
            )
        stamp.touch()

    if config_override is None:
        print(f"writing lichess-bot config for {engine}")
        write_config(
            BOT_DIR / "config.yml.default",
            config_path,
            token,
            ROOT / "build" / engine,
            engine,
            os.environ.get("LICHESS_HASH") or "256",
            os.environ.get("LICHESS_THREADS") or "8",
            BOOK_PATH,
            TABLEBASE,
            os.environ.get("LICHESS_MOVE_OVERHEAD") or "200",
            os.environ.get("LICHESS_PONDER") or "1",
        )
    else:
        print(f"using lichess-bot config {config_path}")

    if setup_bot:
        username, title = fetch_account(token)
        if title.lower() == "bot":
            print(f"Account {username} is already a Lichess bot account.")
        else:
            print(f"This will upgrade the Lichess account {username} to a bot account.")
            print(
                "Bot accounts cannot play normal games and the upgrade cannot be undone."
            )
            try:
                answer = input("Upgrade to a bot account? [y/N] ")
            except EOFError:
                answer = ""
            if answer.lower() not in ("y", "yes"):
                print("Upgrade cancelled.", file=sys.stderr)
                return 1
            upgrade_account(token, username)

    if setup_only:
        print("setup complete")
        print(f"config: {config_path}")
        print(f"run: {venv_python} {BOT_DIR / 'lichess-bot.py'} --config {config_path}")
        return 0

    return subprocess.call(
        [
            str(venv_python),
            str(BOT_DIR / "lichess-bot.py"),
            "--config",
            str(config_path),
        ],
        cwd=str(BOT_DIR),
    )


if __name__ == "__main__":
    raise SystemExit(main())
