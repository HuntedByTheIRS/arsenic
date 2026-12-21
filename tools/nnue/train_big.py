#!/usr/bin/env python3
"""Generate a large self-play dataset and train a wider TROXNNUE v4 network.

Data chunks and the final checkpoint are reused, so rerunning resumes.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()
EXE = ".exe" if os.name == "nt" else ""
VENV_DIR = HOME / ".venvs" / "nnue"
DEFAULT_VENV_PYTHON = VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PY = os.environ.get("NNUE_PYTHON") or str(DEFAULT_VENV_PYTHON)
BULLET = (
    ROOT / "tools" / "nnue" / "bullet" / "target" / "release" / f"arsenic-bullet{EXE}"
).as_posix()
DATAGEN = (ROOT / "build" / "datagen" / f"datagen{EXE}").as_posix()

LOG_HANDLE = None


def usage() -> None:
    print(
        """usage: tools/nnue/train_big.py [options]

Generates HCE self-play data in chunks, converts and shuffles it for Bullet,
trains a network, exports a TROXNNUE file, and inspects it. Existing data
chunks, converted data, and a finished checkpoint are reused on rerun.

Options:
  --games N               total self-play games (default 160000, about 4.8M positions)
  --chunk-games N         games per resumable chunk (default 20000)
  --workers N             datagen worker threads (default 12)
  --depth N               play depth (default 4)
  --label-depth N         deep label search depth (default 6)
  --positions-per-game N  sampled positions per game (default 32)
  --seed N                base seed, incremented per chunk (default 20261221)
  --openings FILE         opening file (default tools/openings_random.txt)
  --hidden N              hidden layer size, up to 1024 (default 1024)
  --format v4|v5          network format (default v4)
  --epochs N              superbatches, one epoch each (default 4)
  --batch-size N          positions per batch (default 16384)
  --lr F                  initial learning rate (default 0.001)
  --final-lr F            final cosine learning rate (default 0.00001)
  --eval-scale F          Bullet eval scale (default 400)
  --wdl F                 constant WDL blend (default 0.0)
  --net-id NAME           run name (default big_v4_<hidden>)
  --out-dir DIR           output directory (default build/nnue/big)
  --val FILE              optional held-out text data for validate.py
  --nice N                nice level for generation and training (default 10)
  -h, --help              show this help

Example:
  nohup tools/nnue/train_big.py > build/nnue/big.log 2>&1 &
  tail -f build/nnue/big/logs/train.log

Resume reuses chunks matching the same seed, chunk size, and game count."""
    )


def say(message: str = "") -> None:
    line = f"{message}\n"
    sys.stdout.write(line)
    sys.stdout.flush()
    if LOG_HANDLE is not None:
        LOG_HANDLE.write(line)
        LOG_HANDLE.flush()


def fail(message: str, code: int = 1) -> int:
    line = f"{message}\n"
    sys.stderr.write(line)
    sys.stderr.flush()
    if LOG_HANDLE is not None:
        LOG_HANDLE.write(line)
        LOG_HANDLE.flush()
    return code


def run_tee(
    command: list[str],
    cwd: Path | None = None,
    extra_handles: list | None = None,
) -> int:
    handles = extra_handles or []
    process = subprocess.Popen(
        command,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if LOG_HANDLE is not None:
            LOG_HANDLE.write(line)
            LOG_HANDLE.flush()
        for handle in handles:
            handle.write(line)
            handle.flush()
    return process.wait()


def run_checked(command: list[str], cwd: Path | None = None) -> None:
    code = run_tee(command, cwd=cwd)
    if code != 0:
        raise SystemExit(code)


def is_executable(path: str | Path) -> bool:
    candidate = Path(path)
    return candidate.is_file() and (os.name == "nt" or os.access(candidate, os.X_OK))


def count_lines(path: Path) -> int:
    return path.read_bytes().count(b"\n")


def main() -> int:
    global LOG_HANDLE, PY

    out_dir = ROOT / "build" / "nnue" / "big"
    total_games = 160000
    chunk_games = 20000
    workers = 12
    play_depth = 4
    label_depth = 6
    positions_per_game = 32
    seed = 20261221
    openings = ROOT / "tools" / "openings_random.txt"
    hidden = 1024
    fmt = "v4"
    epochs = 4
    batch_size = 16384
    lr = "0.001"
    final_lr = "0.00001"
    eval_scale = "400"
    wdl = "0.0"
    net_id = ""
    nice_level = "10"
    val = ""

    value_options = {
        "--games": "total_games",
        "--chunk-games": "chunk_games",
        "--workers": "workers",
        "--depth": "play_depth",
        "--label-depth": "label_depth",
        "--positions-per-game": "positions_per_game",
        "--seed": "seed",
        "--openings": "openings",
        "--hidden": "hidden",
        "--format": "fmt",
        "--epochs": "epochs",
        "--batch-size": "batch_size",
        "--lr": "lr",
        "--final-lr": "final_lr",
        "--eval-scale": "eval_scale",
        "--wdl": "wdl",
        "--net-id": "net_id",
        "--out-dir": "out_dir",
        "--val": "val",
        "--nice": "nice_level",
    }
    values: dict[str, object] = {
        "total_games": total_games,
        "chunk_games": chunk_games,
        "workers": workers,
        "play_depth": play_depth,
        "label_depth": label_depth,
        "positions_per_game": positions_per_game,
        "seed": seed,
        "openings": str(openings),
        "hidden": hidden,
        "fmt": fmt,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "final_lr": final_lr,
        "eval_scale": eval_scale,
        "wdl": wdl,
        "net_id": net_id,
        "out_dir": str(out_dir),
        "val": val,
        "nice_level": nice_level,
    }

    args = sys.argv[1:]
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg in ("-h", "--help"):
            usage()
            return 0
        if arg not in value_options:
            print(f"error: unknown option: {arg}", file=sys.stderr)
            usage()
            return 2
        if index >= len(args) or not args[index]:
            print(f"error: {arg} requires a value", file=sys.stderr)
            usage()
            return 2
        key = value_options[arg]
        raw = args[index]
        index += 1
        if key in (
            "total_games",
            "chunk_games",
            "workers",
            "play_depth",
            "label_depth",
            "positions_per_game",
            "seed",
            "hidden",
            "epochs",
            "batch_size",
        ):
            if not re.fullmatch(r"[0-9]+", raw) or int(raw) < 1:
                print(
                    f"error: {key.upper()} must be a positive integer",
                    file=sys.stderr,
                )
                return 2
            values[key] = int(raw)
        else:
            values[key] = raw

    total_games = int(values["total_games"])
    chunk_games = int(values["chunk_games"])
    workers = int(values["workers"])
    play_depth = int(values["play_depth"])
    label_depth = int(values["label_depth"])
    positions_per_game = int(values["positions_per_game"])
    seed = int(values["seed"])
    openings = Path(str(values["openings"]))
    hidden = int(values["hidden"])
    fmt = str(values["fmt"])
    epochs = int(values["epochs"])
    batch_size = int(values["batch_size"])
    lr = str(values["lr"])
    final_lr = str(values["final_lr"])
    eval_scale = str(values["eval_scale"])
    wdl = str(values["wdl"])
    net_id = str(values["net_id"])
    out_dir = Path(str(values["out_dir"]))
    val = str(values["val"])
    nice_level = str(values["nice_level"])

    if not re.fullmatch(r"[0-9]+", nice_level):
        print("error: NICE_LEVEL must be a non-negative integer", file=sys.stderr)
        return 2
    if hidden > 1024:
        print("error: --hidden is capped at 1024", file=sys.stderr)
        return 2
    if fmt not in ("v4", "v5"):
        print("error: --format must be v4 or v5", file=sys.stderr)
        return 2
    if not openings.is_file():
        print(f"error: opening file not found: {openings}", file=sys.stderr)
        return 1
    if val and not Path(val).is_file():
        print(f"error: validation file not found: {val}", file=sys.stderr)
        return 1
    if not net_id:
        net_id = f"big_{fmt}_{hidden}"

    data_dir = out_dir / "data"
    log_dir = out_dir / "logs"
    data_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    LOG_HANDLE = (log_dir / "train.log").open("w", encoding="utf-8", buffering=1)

    say("Building datagen (no-op if current)...")
    result = subprocess.run(
        [sys.executable, str(ROOT / "build.py"), "--release", "--native", "datagen"],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode != 0:
        return result.returncode
    if not is_executable(BULLET):
        say("Building arsenic-bullet...")
        run_checked(
            ["cargo", "build", "--release"], cwd=ROOT / "tools" / "nnue" / "bullet"
        )
    if not is_executable(PY):
        say(f"Creating NNUE Python environment at {VENV_DIR}...")
        run_checked([sys.executable, "-m", "venv", str(VENV_DIR)])
        venv_python = str(
            VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
        run_checked(
            [
                venv_python,
                "-m",
                "pip",
                "install",
                "-r",
                str(ROOT / "tools" / "nnue" / "requirements.txt"),
            ]
        )
        PY = venv_python

    nice_cmd: list[str] = []
    if int(nice_level) > 0 and os.name != "nt":
        niceness = shutil.which("nice")
        if niceness:
            nice_cmd = ["nice", "-n", nice_level]

    chunks = (total_games + chunk_games - 1) // chunk_games
    say(
        f"Dataset: {total_games} games in {chunks} chunks ({chunk_games} max each), {workers} workers"
    )
    for index in range(chunks):
        remaining = total_games - index * chunk_games
        games = min(chunk_games, remaining)
        chunk_seed = seed + index
        label = f"{index:04d}"
        chunk = data_dir / f"chunk-{label}-seed-{chunk_seed}.txt"
        if chunk.is_file() and chunk.stat().st_size > 0:
            say(f"[{index + 1}/{chunks}] reusing {chunk} ({count_lines(chunk)} positions)")
            continue
        tmp = Path(f"{chunk}.tmp.{os.getpid()}")
        say(f"[{index + 1}/{chunks}] generating {games} games, seed {chunk_seed}")
        chunk_log = log_dir / f"chunk-{label}.log"
        command = nice_cmd + [
            DATAGEN,
            "--out",
            str(tmp),
            "--games",
            str(games),
            "--depth",
            str(play_depth),
            "--label-depth",
            str(label_depth),
            "--label-interval",
            "1",
            "--positions-per-game",
            str(positions_per_game),
            "--workers",
            str(workers),
            "--seed",
            str(chunk_seed),
            "--eval",
            "handcrafted",
            "--openings",
            str(openings),
        ]
        with chunk_log.open("wb") as handle:
            result = subprocess.run(
                command,
                cwd=str(ROOT),
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode != 0:
            return result.returncode
        if not tmp.is_file() or tmp.stat().st_size == 0:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
            return fail(
                f"error: chunk generation produced no positions; see {chunk_log}"
            )
        os.replace(tmp, chunk)
        say(f"[{index + 1}/{chunks}] wrote {count_lines(chunk)} positions to {chunk}")

    chunks_done = sorted(
        (path for path in data_dir.glob("chunk-*.txt") if path.is_file()),
        key=lambda path: path.as_posix(),
    )
    if not chunks_done:
        return fail(f"error: no data chunks found in {data_dir}")

    merged = out_dir / "merged.txt"
    needs_merge = (
        not merged.is_file()
        or merged.stat().st_size == 0
        or any(chunk.stat().st_mtime > merged.stat().st_mtime for chunk in chunks_done)
    )
    if needs_merge:
        say(f"Merging {len(chunks_done)} chunks into {merged}")
        tmp = Path(f"{merged}.tmp.{os.getpid()}")
        with tmp.open("wb") as target:
            for chunk in chunks_done:
                with chunk.open("rb") as source:
                    shutil.copyfileobj(source, target)
        os.replace(tmp, merged)

    bullet_text = out_dir / "merged.bullet.txt"
    if (
        not bullet_text.is_file()
        or bullet_text.stat().st_size == 0
        or merged.stat().st_mtime > bullet_text.stat().st_mtime
    ):
        say("Converting text data for Bullet...")
        run_checked(
            [PY, str(ROOT / "tools" / "nnue" / "bullet_data.py"), str(merged), str(bullet_text)]
        )

    raw_data = out_dir / "merged.data"
    if (
        not raw_data.is_file()
        or raw_data.stat().st_size == 0
        or bullet_text.stat().st_mtime > raw_data.stat().st_mtime
    ):
        say("Converting to BulletFormat...")
        run_checked(
            [BULLET, "convert", "--input", str(bullet_text), "--output", str(raw_data)]
        )

    shuf_data = out_dir / "merged.shuf.data"
    if (
        not shuf_data.is_file()
        or shuf_data.stat().st_size == 0
        or raw_data.stat().st_mtime > shuf_data.stat().st_mtime
    ):
        say("Shuffling BulletFormat data...")
        run_checked(
            [
                BULLET,
                "shuffle",
                "--input",
                str(raw_data),
                "--output",
                str(shuf_data),
                "--seed",
                "1",
            ]
        )

    positions = shuf_data.stat().st_size // 32 if shuf_data.is_file() else 0
    if positions < 1:
        return fail("error: shuffled dataset is empty")
    batches_per_superbatch = max(1, positions // batch_size)
    train_positions = batches_per_superbatch * batch_size * epochs

    trainer_dir = out_dir / "bullet"
    ckpt_dir = trainer_dir / f"{net_id}-{epochs}"
    ckpt = ckpt_dir / "quantised.bin"
    if ckpt.is_file() and ckpt.stat().st_size > 0:
        say(f"Reusing checkpoint {ckpt}")
    else:
        say(
            f"Training: hidden={hidden} format={fmt} positions={positions} "
            f"epochs={epochs} total_training_positions={train_positions}"
        )
        train_args = [
            "--data",
            str(shuf_data),
            "--out-dir",
            str(trainer_dir),
            "--net-id",
            net_id,
            "--format",
            fmt,
            "--hidden",
            str(hidden),
            "--superbatches",
            str(epochs),
            "--batch-size",
            str(batch_size),
            "--batches-per-superbatch",
            str(batches_per_superbatch),
            "--lr",
            lr,
            "--final-lr",
            final_lr,
            "--lr-schedule",
            "cosine",
            "--wdl",
            wdl,
            "--eval-scale",
            eval_scale,
            "--save-rate",
            "1",
        ]
        if fmt == "v5":
            train_args.extend(["--king-buckets", "8"])
        run_checked(nice_cmd + [BULLET, *train_args])

    if not ckpt.is_file() or ckpt.stat().st_size == 0:
        return fail(f"error: training did not produce {ckpt}")

    out_net = out_dir / f"{net_id}.nnue"
    export_args = [
        "--hidden",
        str(hidden),
        "--buckets",
        "8",
        "--format",
        fmt,
        "--eval-scale",
        eval_scale,
    ]
    if fmt == "v5":
        export_args.extend(["--king-buckets", "8"])
    say(f"Exporting {out_net}")
    run_checked(
        [
            PY,
            str(ROOT / "tools" / "nnue" / "bullet_export.py"),
            str(ckpt),
            str(out_net),
            *export_args,
        ]
    )
    run_checked(
        [PY, str(ROOT / "tools" / "nnue" / "arsenic_nnue.py"), "inspect", "--net", str(out_net)]
    )

    if val:
        say(f"Validating on {val}")
        validate_log_path = log_dir / "validate.log"
        with validate_log_path.open("w", encoding="utf-8") as validate_log:
            code = run_tee(
                [
                    PY,
                    str(ROOT / "tools" / "nnue" / "validate.py"),
                    "--net",
                    str(out_net),
                    "--data",
                    val,
                ],
                extra_handles=[validate_log],
            )
        if code != 0:
            return code

    say()
    say("Done.")
    say(f"Network: {out_net}")
    say(
        f"Dataset: {positions} positions, {epochs} epochs, {train_positions} training positions"
    )
    say("Test it with:")
    say(
        "  python3 tools/match.py --a build/arsenic/arsenic --b build/arsenic/arsenic \\"
    )
    say(
        "    --games 200 --a-depth 6 --b-depth 6 --openings tools/openings_random.txt \\"
    )
    say(
        f'    --a-option "EvalFile={out_net}" --b-option "EvalFile=<embedded>"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
