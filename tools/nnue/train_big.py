#!/usr/bin/env python3
"""Generate a large self-play dataset and train a wider TROXNNUE v4 network.

Data chunks and the final checkpoint are reused, so rerunning resumes.
"""

from __future__ import annotations

import json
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
ARSP = (ROOT / "build" / "arsp" / f"arsp{EXE}").as_posix()

LOG_HANDLE = None


def usage() -> None:
    print(
        """usage: tools/nnue/train_big.py [options]

Generates HCE self-play data in ARSP chunks, merges them into one ARSP dataset,
decodes and curates it into a BulletFormat .data file (dedup by board key, drop
clamped mate labels, append horizontal mirror copies, shuffle), trains a network
directly from that file with the legacy --data loader, exports a TROXNNUE file,
and inspects it. Existing chunks, the curated dataset, and a finished checkpoint
are reused on rerun.

Options:
  --games N               total self-play games (default 160000, about 4.8M positions)
  --chunk-games N         games per resumable chunk (default 20000)
  --workers N             datagen worker threads (default 12)
  --depth N               play depth (default 4)
  --label-depth N         deep label search depth (default 6)
  --positions-per-game N  sampled positions per game (default 32)
  --seed N                base seed, incremented per chunk (default 20261221)
  --openings FILE         opening file (default tools/openings_random.txt)
  --hidden N              hidden layer size, up to 1024 (default 512)
  --format v4|v5          network format (default v4)
  --epochs N              superbatches, one epoch each (default 4)
  --batch-size N          positions per batch (default 16384)
  --lr F                  initial learning rate (default 0.001)
  --final-lr F            final cosine learning rate (default 0.00001)
  --eval-scale F          Bullet eval scale (default 400)
  --wdl F                 constant WDL blend (default 0.0)
  --curate                dedup, drop mate labels, mirror, and shuffle training data (default)
  --no-curate             train directly from the merged ARSP dataset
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


def arsp_positions(dataset: Path) -> int:
    manifest_path = dataset / "manifest.json"
    if not manifest_path.is_file():
        return 0
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    positions = manifest.get("positions", 0)
    return positions if isinstance(positions, int) and positions > 0 else 0


def merge_arsp_datasets(chunks: list[Path], target: Path) -> int:
    """Combine chunk datasets by hardlinking shards and merging manifests."""
    manifests = []
    for chunk in chunks:
        manifest_path = chunk / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"error: missing manifest in {chunk}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifests.append((chunk, manifest))
    if not manifests:
        return 0
    schema_id = manifests[0][1].get("schema_id")
    format_id = manifests[0][1].get("format")
    version = manifests[0][1].get("version")
    for chunk, manifest in manifests:
        if (
            manifest.get("format") != format_id
            or manifest.get("version") != version
            or manifest.get("schema_id") != schema_id
        ):
            raise SystemExit(f"error: ARSP manifest mismatch in {chunk}")
    temporary = Path(f"{target}.tmp.{os.getpid()}")
    if temporary.exists():
        shutil.rmtree(temporary)
    (temporary / "models").mkdir(parents=True)
    (temporary / "shards").mkdir(parents=True)
    models: dict[str, dict] = {}
    shards: list[dict] = []
    seen_shards: set[str] = set()

    def link_or_copy(source: Path, destination: Path) -> None:
        if destination.exists():
            destination.unlink()
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)

    for chunk, manifest in manifests:
        for model in manifest.get("models", []):
            sha = model["sha256"]
            if sha in models:
                continue
            relative = model["file"]
            source = chunk / relative
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            link_or_copy(source, destination)
            models[sha] = model
        for shard in manifest.get("shards", []):
            key = f"{shard['sha256']}:{shard['file']}"
            if key in seen_shards:
                continue
            seen_shards.add(key)
            relative = shard["file"]
            source = chunk / relative
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            link_or_copy(source, destination)
            shards.append(shard)
    positions = sum(shard["positions"] for shard in shards)
    merged_manifest = {
        "format": format_id,
        "version": version,
        "schema_id": schema_id,
        "models": sorted(models.values(), key=lambda entry: entry["file"]),
        "shards": shards,
        "positions": positions,
    }
    (temporary / "manifest.json").write_text(
        json.dumps(merged_manifest, indent=2) + "\n", encoding="utf-8"
    )
    if target.exists():
        shutil.rmtree(target)
    temporary.rename(target)
    return positions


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
    hidden = 512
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
    curate = True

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
        "curate": curate,
    }

    args = sys.argv[1:]
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if arg in ("-h", "--help"):
            usage()
            return 0
        if arg == "--curate":
            values["curate"] = True
            continue
        if arg == "--no-curate":
            values["curate"] = False
            continue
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
    curate = bool(values["curate"])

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

    say("Building datagen and arsp (no-op if current)...")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "build.py"),
            "--release",
            "--native",
            "datagen",
            "arsp",
        ],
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
        chunk = data_dir / f"chunk-{label}-seed-{chunk_seed}.arsp"
        legacy = data_dir / f"chunk-{label}-seed-{chunk_seed}.txt"
        if chunk.is_dir() and arsp_positions(chunk) > 0:
            say(
                f"[{index + 1}/{chunks}] reusing {chunk} "
                f"({arsp_positions(chunk)} positions)"
            )
            continue
        if legacy.is_file() and legacy.stat().st_size > 0:
            say(f"[{index + 1}/{chunks}] packing legacy text chunk {legacy}")
            tmp = Path(f"{chunk}.tmp.{os.getpid()}")
            if tmp.exists():
                shutil.rmtree(tmp)
            run_checked(
                [ARSP, "pack", "--input", str(legacy), "--dataset", str(tmp)]
            )
            if arsp_positions(tmp) < 1:
                shutil.rmtree(tmp, ignore_errors=True)
                return fail(f"error: packing legacy chunk {legacy} produced no positions")
            if chunk.exists():
                shutil.rmtree(chunk)
            os.replace(tmp, chunk)
            say(
                f"[{index + 1}/{chunks}] wrote {arsp_positions(chunk)} positions to {chunk}"
            )
            continue
        tmp = Path(f"{chunk}.tmp.{os.getpid()}")
        if tmp.exists():
            shutil.rmtree(tmp)
        say(f"[{index + 1}/{chunks}] generating {games} games, seed {chunk_seed}")
        chunk_log = log_dir / f"chunk-{label}.log"
        command = nice_cmd + [
            DATAGEN,
            "--out",
            str(tmp),
            "--format",
            "arsp",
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
            shutil.rmtree(tmp, ignore_errors=True)
            return result.returncode
        if not tmp.is_dir() or arsp_positions(tmp) < 1:
            shutil.rmtree(tmp, ignore_errors=True)
            return fail(
                f"error: chunk generation produced no positions; see {chunk_log}"
            )
        if chunk.exists():
            shutil.rmtree(chunk)
        os.replace(tmp, chunk)
        say(
            f"[{index + 1}/{chunks}] wrote {arsp_positions(chunk)} positions to {chunk}"
        )

    chunks_done = sorted(
        (
            path
            for path in data_dir.glob("chunk-*.arsp")
            if path.is_dir() and arsp_positions(path) > 0
        ),
        key=lambda path: path.as_posix(),
    )
    if not chunks_done:
        return fail(f"error: no data chunks found in {data_dir}")

    merged = out_dir / "merged.arsp"
    expected_positions = sum(arsp_positions(chunk) for chunk in chunks_done)
    merged_manifest = merged / "manifest.json"
    needs_merge = (
        not merged_manifest.is_file()
        or arsp_positions(merged) != expected_positions
        or any(
            (chunk / "manifest.json").stat().st_mtime
            > merged_manifest.stat().st_mtime
            for chunk in chunks_done
        )
    )
    if needs_merge:
        say(f"Merging {len(chunks_done)} ARSP chunks into {merged}")
        merge_arsp_datasets(chunks_done, merged)

    source_positions = arsp_positions(merged)
    if source_positions < 1:
        return fail("error: merged ARSP dataset is empty")

    curated_data: Path | None = None
    if curate:
        decoded = out_dir / "merged.decoded.data"
        curated_data = out_dir / "merged.curated.data"
        curation_stats_path = out_dir / "merged.curated.json"
        merged_mtime = merged_manifest.stat().st_mtime
        needs_curation = (
            not curated_data.is_file()
            or curated_data.stat().st_size % 32 != 0
            or not curation_stats_path.is_file()
            or curated_data.stat().st_mtime < merged_mtime
            or curation_stats_path.stat().st_mtime < merged_mtime
        )
        if needs_curation:
            if (
                not decoded.is_file()
                or decoded.stat().st_size % 32 != 0
                or decoded.stat().st_mtime < merged_mtime
            ):
                say(f"Decoding {merged} to {decoded}")
                run_checked(
                    nice_cmd
                    + [
                        ARSP,
                        "bullet",
                        "--dataset",
                        str(merged),
                        "--output",
                        str(decoded),
                    ]
                )
            say(f"Curating {decoded} to {curated_data}")
            curate_flags = [
                "--curate",
                "--dedup",
                "--drop-mates",
            ]
            if fmt == "v4":
                # v5 inputs already mirror files around the king, so mirrored
                # copies add no new feature patterns.
                curate_flags.append("--mirror")
            curate_flags.extend(
                [
                    "--shuffle-seed",
                    "1",
                    "--stats",
                    str(curation_stats_path),
                    str(decoded),
                    str(curated_data),
                ]
            )
            run_checked(
                nice_cmd
                + [
                    PY,
                    str(ROOT / "tools" / "nnue" / "bullet_data.py"),
                    *curate_flags,
                ]
            )
        else:
            say(f"Reusing curated dataset {curated_data}")
        positions = curated_data.stat().st_size // 32
        if positions < 1:
            return fail(f"error: curated dataset {curated_data} is empty")
        say(
            f"Curated {source_positions} ARSP positions into "
            f"{positions} BulletFormat records"
        )
        training_source = ["--data", str(curated_data)]
    else:
        positions = source_positions
        training_source = ["--arsp", str(merged)]
    batches_per_superbatch = max(1, positions // batch_size)
    train_positions = batches_per_superbatch * batch_size * epochs

    trainer_dir = out_dir / "bullet"
    ckpt_dir = trainer_dir / f"{net_id}-{epochs}"
    ckpt = ckpt_dir / "quantised.bin"
    if ckpt.is_file() and ckpt.stat().st_size > 0:
        say(f"Reusing checkpoint {ckpt}")
    else:
        training_format = "curated data" if curate else "ARSP"
        say(
            f"Training: hidden={hidden} format={fmt} positions={positions} "
            f"source={training_format} epochs={epochs} "
            f"total_training_positions={train_positions}"
        )
        train_args = [
            *training_source,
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
    if curate and curated_data is not None:
        say(
            f"Curated from {source_positions} ARSP positions "
            f"({out_dir / 'merged.curated.json'})"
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
