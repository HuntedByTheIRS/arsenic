#!/usr/bin/env python3
"""Network-as-teacher self-play loop for Arsenic NNUE.

Each iteration plays shallow self-play games with the current teacher network,
labels sampled positions with a deeper network search, curates the dataset,
trains a fresh TROXNNUE v4 network with the established recipe, exports it,
validates it on a no-overlap held-out deep-labeled set, runs the loss-derived
tactics gate, and gates it against the teacher with an STC SPRT match.  A
candidate is promoted only when both the tactics gate and the match gate pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

NNUE_DIR = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
EXE = ".exe" if os.name == "nt" else ""


def default_python() -> str:
    configured = os.environ.get("NNUE_PYTHON")
    if configured:
        return configured
    candidate = Path.home() / ".venvs" / "nnue" / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python"
    )
    if candidate.is_file():
        return str(candidate)
    return sys.executable


@dataclass
class StepResult:
    command: list[str]
    returncode: int
    seconds: float
    output: str
    reused: bool = False


Runner = Callable[[list[str], Path], tuple[int, str, float]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_subprocess(command: list[str], log_path: Path) -> tuple[int, str, float]:
    started = time.monotonic()
    process = subprocess.run(
        [str(part) for part in command],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        check=False,
    )
    seconds = time.monotonic() - started
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(process.stdout, encoding="utf-8")
    return process.returncode, process.stdout, seconds


def file_fingerprint(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def cached_result(
    meta_path: Path,
    command: list[str],
    outputs: list[Path],
    force: bool,
    inputs: list[Path] | None = None,
) -> StepResult | None:
    if force or not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    expected = [str(part) for part in command]
    if meta.get("command") != expected:
        return None
    if not all(Path(output).exists() for output in outputs):
        return None
    if inputs is not None:
        expected_inputs = [file_fingerprint(path) for path in inputs]
        if meta.get("inputs") is not None and meta.get("inputs") != expected_inputs:
            return None
    return StepResult(
        command=expected,
        returncode=int(meta.get("returncode", 0)),
        seconds=float(meta.get("seconds", 0.0)),
        output=str(meta.get("output", "")),
        reused=True,
    )


def run_cached(
    step_dir: Path,
    name: str,
    command: list[str],
    outputs: list[Path],
    force: bool = False,
    runner: Runner | None = None,
    inputs: list[Path] | None = None,
    allow_failure: bool = False,
) -> StepResult:
    step_dir.mkdir(parents=True, exist_ok=True)
    meta_path = step_dir / f"step_{name}.json"
    log_path = step_dir / f"{name}.log"
    cached = cached_result(meta_path, command, outputs, force, inputs)
    if cached is not None:
        print(f"  {name}: reusing cached result ({cached.seconds:.1f}s)")
        return cached
    runner_impl = runner or run_subprocess
    code, output, seconds = runner_impl(command, log_path)
    step_dir.mkdir(parents=True, exist_ok=True)
    log_path.write_text(output, encoding="utf-8")
    result = StepResult(
        command=[str(part) for part in command],
        returncode=code,
        seconds=seconds,
        output=output,
        reused=False,
    )
    if code != 0 and not allow_failure:
        tail = "\n".join(output.splitlines()[-20:])
        raise SystemExit(
            f"error: {name} failed with exit code {code}: {' '.join(result.command)}\n{tail}"
        )
    meta = {
        "command": result.command,
        "returncode": code,
        "seconds": seconds,
        "outputs": [str(output) for output in outputs],
        "inputs": (
            [file_fingerprint(path) for path in inputs]
            if inputs is not None
            else None
        ),
        "output": output,
    }
    meta_path.write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------


def parse_datagen_output(text: str) -> dict[str, Any]:
    pattern = re.compile(
        r"wrote (?P<path>.+?) with (?P<positions>\d+) positions "
        r"\((?P<appended>\d+) appended in (?P<shards>\d+) shard\(s\), "
        r"(?P<duplicates>\d+) duplicates skipped, "
        r"(?P<sampled>\d+) sampled from (?P<games>\d+) self-play games\)"
    )
    matches = list(pattern.finditer(text))
    if not matches:
        raise ValueError(f"cannot parse datagen output: {text[-500:]}")
    match = matches[-1]
    return {
        "path": match.group("path"),
        "positions": int(match.group("positions")),
        "appended_positions": int(match.group("appended")),
        "shards": int(match.group("shards")),
        "duplicates_skipped": int(match.group("duplicates")),
        "sampled_positions": int(match.group("sampled")),
        "games": int(match.group("games")),
    }


def _kv_value(token: str) -> Any:
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        return token


def parse_validate_output(text: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if "=" not in stripped:
            continue
        if not (
            stripped.startswith("positions=") or stripped.startswith("loss=")
        ):
            continue
        for token in stripped.split():
            if "=" not in token:
                continue
            key, value = token.split("=", 1)
            metrics[key] = _kv_value(value)
    if "loss" not in metrics:
        raise ValueError(f"cannot parse validate output: {text[-500:]}")
    return metrics


def parse_training_output(text: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    total = re.search(r"Total Training Time: (\d+)h (\d+)m (\d+)s", text)
    if total:
        metrics["reported_total_seconds"] = (
            int(total.group(1)) * 3600 + int(total.group(2)) * 60 + int(total.group(3))
        )
    rates = re.findall(
        r"running loss ([0-9.eE+-]+) \| ([0-9]+) pos/sec", text
    )
    if rates:
        metrics["final_running_loss"] = float(rates[-1][0])
        metrics["reported_positions_per_second"] = int(rates[-1][1])
    saved = re.findall(r"Saved \[(.+?)\]", text)
    if saved:
        metrics["checkpoints_saved"] = len(saved)
        metrics["last_checkpoint"] = saved[-1]
    warning = re.search(
        r"warning: output weights[^\n]*", text, flags=re.IGNORECASE
    )
    if warning:
        metrics["output_weight_warning"] = warning.group(0)
    return metrics


def parse_export_output(text: str) -> dict[str, Any]:
    pattern = re.compile(
        r"wrote (?P<path>.+?) \((?P<bytes>\d+) bytes\): format=(?P<format>v\d+) "
        r"hidden=(?P<hidden>\d+) buckets=(?P<buckets>\d+).*?"
        r"eval_scale=(?P<eval_scale>[0-9.]+) \(q8=(?P<q8>\d+)\) "
        r"max_output_weight=(?P<max_output_weight>\d+) "
        r"output_weight_near_limit=(?P<near_limit>\d+) "
        r"output_weight_at_limit=(?P<at_limit>\d+) "
        r"output_weight_above_limit=(?P<above_limit>\d+) "
        r"sha256=(?P<sha256>[0-9a-f]+) checksum=(?P<checksum>[0-9a-f]+)"
    )
    matches = list(pattern.finditer(text))
    if not matches:
        raise ValueError(f"cannot parse export output: {text[-500:]}")
    match = matches[-1]
    return {
        "path": match.group("path"),
        "bytes": int(match.group("bytes")),
        "format": match.group("format"),
        "hidden": int(match.group("hidden")),
        "buckets": int(match.group("buckets")),
        "eval_scale": float(match.group("eval_scale")),
        "q8": int(match.group("q8")),
        "max_output_weight": int(match.group("max_output_weight")),
        "output_weight_near_limit": int(match.group("near_limit")),
        "output_weight_at_limit": int(match.group("at_limit")),
        "output_weight_above_limit": int(match.group("above_limit")),
        "sha256": match.group("sha256"),
        "checksum": match.group("checksum"),
    }


def parse_overlap_output(text: str) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for match in re.finditer(r"(\w+)=([^\s]+)", text):
        values[match.group(1)] = _kv_value(match.group(2))
    if "matched_lines" not in values:
        raise ValueError(f"cannot parse overlap output: {text[-500:]}")
    return values


def parse_match_output(text: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    score = re.search(
        r"^Score \([^)]*\): ([\d.]+)/(\d+) \(([\d.]+)%\)", text, re.MULTILINE
    )
    if score:
        result["score"] = float(score.group(1))
        result["games"] = int(score.group(2))
        result["score_fraction"] = float(score.group(3)) / 100.0
    elo = re.search(
        r"^Elo difference \([^)]*\): ([+-]?[\d.]+|-inf|\+inf)", text, re.MULTILINE
    )
    if elo:
        raw = elo.group(1)
        result["elo"] = None if "inf" in raw else float(raw)
    ci = re.search(
        r"^Elo difference \d+% CI \([^)]*\): (\S+) to (\S+)", text, re.MULTILINE
    )
    if ci:
        result["elo_ci"] = {
            "low": None if "inf" in ci.group(1) else float(ci.group(1)),
            "high": None if "inf" in ci.group(2) else float(ci.group(2)),
        }
    sprt = re.search(
        r"^SPRT: (accept H1|accept H0|continue) after (\d+) games "
        r"\(LLR ([+-]?[\d.]+) (?:>= upper|<= lower|within) [^;]+; "
        r"elo0=([\d.+-]+), elo1=([\d.+-]+), alpha=([\d.+-]+), beta=([\d.+-]+)\)",
        text,
        re.MULTILINE,
    )
    if sprt:
        labels = {"accept H1": "accept_h1", "accept H0": "accept_h0",
                  "continue": "continue"}
        result["sprt"] = {
            "decision": labels[sprt.group(1)],
            "games": int(sprt.group(2)),
            "llr": float(sprt.group(3)),
            "elo0": float(sprt.group(4)),
            "elo1": float(sprt.group(5)),
            "alpha": float(sprt.group(6)),
            "beta": float(sprt.group(7)),
        }
    return result


def parse_tactics_output(text: str) -> dict[str, Any]:
    summary = re.search(
        r"^Summary: (\d+) passed, (\d+) failed of (\d+)", text, re.MULTILINE
    )
    gates = re.findall(r"^Gate: (PASS|FAIL)\s*$", text, re.MULTILINE)
    failed_positions: list[dict[str, Any]] = []
    for line in text.splitlines():
        failed = re.match(r"^FAIL\s+(\d+)\.\s+(.*)$", line)
        if not failed:
            continue
        index = int(failed.group(1))
        rest = failed.group(2)
        if ": bestmove " in rest:
            name, detail = rest.split(": bestmove ", 1)
            detail = "bestmove " + detail
        elif ": engine error" in rest:
            name, detail = rest.split(": engine error", 1)
            detail = "engine error" + detail
        elif ": " in rest:
            name, detail = rest.rsplit(": ", 1)
        else:
            name, detail = rest, ""
        failed_positions.append(
            {"index": index, "name": name, "detail": detail}
        )
    if summary is None and not gates:
        raise ValueError(f"cannot parse tactics output: {text[-500:]}")
    gate = gates[-1] if gates else (
        "PASS" if summary and int(summary.group(2)) == 0 else "FAIL"
    )
    result: dict[str, Any] = {
        "gate": gate,
        "passed": gate == "PASS",
        "failed_positions": failed_positions,
    }
    if summary:
        result["passed_positions"] = int(summary.group(1))
        result["failed"] = int(summary.group(2))
        result["total"] = int(summary.group(3))
    return result


def parse_make_validation_output(text: str) -> dict[str, Any]:
    match = re.search(
        r"wrote (\d+) positions to (.+?) \(sha256 ([0-9a-f]+), matched (\d+) lines",
        text,
    )
    if not match:
        raise ValueError(f"cannot parse make_validation_set output: {text[-500:]}")
    return {
        "positions": int(match.group(1)),
        "path": match.group(2),
        "sha256": match.group(3),
        "matched_lines": int(match.group(4)),
    }


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def build_datagen_command(
    config: argparse.Namespace,
    base_net: Path,
    output: Path,
    seed: int,
) -> list[str]:
    return [
        str(config.datagen),
        "--out",
        str(output),
        "--format",
        "axcp",
        "--games",
        str(config.games),
        "--depth",
        str(config.depth),
        "--label-depth",
        str(config.label_depth),
        "--label-interval",
        str(config.label_interval),
        "--positions-per-game",
        str(config.positions_per_game),
        "--skip-plies",
        str(config.skip_plies),
        "--random-plies",
        str(config.random_plies),
        "--random-move-permille",
        str(config.random_move_permille),
        "--workers",
        str(config.workers),
        "--seed",
        str(seed),
        "--eval",
        "nnue",
        "--net",
        str(base_net),
        "--openings",
        str(config.openings),
    ]


def build_decode_command(
    config: argparse.Namespace, dataset: Path, output: Path
) -> list[str]:
    return [
        str(config.axcp),
        "bullet",
        "--dataset",
        str(dataset),
        "--output",
        str(output),
    ]


def build_curate_command(
    config: argparse.Namespace,
    decoded: Path,
    curated: Path,
    stats_path: Path,
) -> list[str]:
    return [
        str(config.python),
        str(NNUE_DIR / "bullet_data.py"),
        "--curate",
        "--dedup",
        "--drop-mates",
        "--shuffle-seed",
        str(config.shuffle_seed),
        "--stats",
        str(stats_path),
        str(decoded),
        str(curated),
    ]


def build_train_command(
    config: argparse.Namespace,
    curated: Path,
    trainer_dir: Path,
    net_id: str,
    plan: Any,
) -> list[str]:
    command = [
        str(config.bullet),
        "--data",
        str(curated),
        "--out-dir",
        str(trainer_dir),
        "--net-id",
        net_id,
        "--format",
        str(config.net_format),
        "--hidden",
        str(config.hidden),
        "--superbatches",
        str(plan.superbatches),
        "--batch-size",
        str(plan.batch_size),
        "--batches-per-superbatch",
        str(plan.batches_per_superbatch),
        "--lr",
        str(config.lr),
        "--final-lr",
        str(config.final_lr),
        "--lr-schedule",
        "cosine",
        "--wdl",
        str(config.wdl),
        "--eval-scale",
        str(config.eval_scale),
        "--save-rate",
        "1",
        "--threads",
        str(config.threads),
    ]
    if config.net_format == "v5":
        command.extend(["--king-buckets", str(config.king_buckets)])
    return command


def build_export_command(
    config: argparse.Namespace, checkpoint: Path, output: Path
) -> list[str]:
    command = [
        str(config.python),
        str(NNUE_DIR / "bullet_export.py"),
        str(checkpoint),
        str(output),
        "--hidden",
        str(config.hidden),
        "--buckets",
        str(config.buckets),
        "--format",
        str(config.net_format),
        "--eval-scale",
        str(config.eval_scale),
    ]
    if config.net_format == "v5":
        command.extend(["--king-buckets", str(config.king_buckets)])
    return command


def build_make_validation_command(
    config: argparse.Namespace,
    curated: Path,
    output: Path,
    stats_path: Path,
) -> list[str]:
    return [
        str(config.python),
        str(NNUE_DIR / "make_validation_set.py"),
        "--metadata",
        str(config.val_metadata),
        "--datagen",
        str(config.datagen),
        "--data",
        str(curated),
        "--out",
        str(output),
        "--stats",
        str(stats_path),
        "--workers",
        str(config.workers),
        "--allow-mismatch",
        "--mirror-disjoint",
    ]


def build_overlap_command(
    config: argparse.Namespace,
    val_path: Path,
    curated: Path,
    stats_path: Path,
) -> list[str]:
    return [
        str(config.python),
        str(NNUE_DIR / "check_overlap.py"),
        "--val",
        str(val_path),
        "--data",
        str(curated),
        "--stats",
        str(stats_path),
    ]


def build_validate_command(
    config: argparse.Namespace, net: Path, data: Path
) -> list[str]:
    return [
        str(config.python),
        str(NNUE_DIR / "validate.py"),
        "--net",
        str(net),
        "--data",
        str(data),
        "--wdl",
        str(config.wdl),
    ]


def resolve_gate_tool(
    explicit: Path | None, root: Path = ROOT
) -> tuple[Path, bool]:
    """Return the gate script path and whether it is tools/gate.py."""
    if explicit is not None:
        return explicit, explicit.name == "gate.py"
    gate = root / "tools" / "gate.py"
    if gate.is_file():
        return gate, True
    return root / "tools" / "match.py", False


def build_match_command(
    config: argparse.Namespace,
    candidate: Path,
    base: Path,
    gate_tool: Path,
) -> list[str]:
    openings = config.match_openings or config.openings
    return [
        str(config.python),
        str(gate_tool),
        "--a",
        str(config.arsenic),
        "--b",
        str(config.arsenic),
        "--games",
        str(config.match_games),
        "--a-tc",
        str(config.tc),
        "--b-tc",
        str(config.tc),
        "--openings",
        str(openings),
        "--seed",
        str(config.match_seed),
        "--parallel",
        str(config.match_parallel),
        "--sprt",
        str(config.sprt[0]),
        str(config.sprt[1]),
        "--alpha",
        str(config.alpha),
        "--beta",
        str(config.beta),
        "--a-option",
        f"Threads={config.engine_threads}",
        "--a-option",
        f"EvalFile={candidate}",
        "--b-option",
        f"Threads={config.engine_threads}",
        "--b-option",
        f"EvalFile={base}",
        "--quiet",
    ]


def resolve_tactics_tool(
    explicit: Path | None, root: Path = ROOT
) -> Path:
    if explicit is not None:
        return Path(explicit)
    return Path(root) / "tools" / "tactics.py"


def build_tactics_command(
    config: argparse.Namespace,
    candidate: Path,
    tactics_tool: Path,
) -> list[str]:
    return [
        str(config.python),
        str(tactics_tool),
        "--engine",
        str(config.arsenic),
        "--eval-file",
        str(candidate),
        "--depth",
        str(config.tactics_depth),
        "--timeout",
        str(config.tactics_timeout),
    ]


# ---------------------------------------------------------------------------
# Recipe and iteration
# ---------------------------------------------------------------------------


def compute_iteration_recipe(
    config: argparse.Namespace, dataset_positions: int
) -> Any:
    import recipe

    batch_size = int(config.batch_size)
    if config.target_positions is not None:
        target = int(config.target_positions)
    elif config.profile == "low-data":
        target = recipe.low_data_target_positions(dataset_positions)
    else:
        target = recipe.DEFAULT_TARGET_POSITIONS
    return recipe.compute_recipe(
        dataset_positions,
        target,
        batch_size=batch_size,
        max_epochs=int(config.max_epochs),
    )


def count_positions_text(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                count += 1
    return count


def run_iteration(
    config: argparse.Namespace,
    iteration: int,
    base_net: Path,
    runner: Runner | None = None,
) -> dict[str, Any]:
    work_dir = Path(config.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    iter_dir = work_dir / f"iter_{iteration:03d}"
    if config.force and iter_dir.exists():
        shutil.rmtree(iter_dir)
    iter_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.seed) + iteration
    base_net = Path(base_net).resolve() if Path(base_net).exists() else Path(base_net)
    record: dict[str, Any] = {
        "iteration": iteration,
        "seed": seed,
        "base_net": str(base_net),
        "work_dir": str(iter_dir),
    }
    print(f"iteration {iteration}: teacher {base_net}")

    # 1. Generate self-play data with the teacher network.
    gen_axcp = iter_dir / "generated.axcp"
    gen_command = build_datagen_command(config, base_net, gen_axcp, seed)
    gen_out = [gen_axcp / "manifest.json"]
    hit = cached_result(
        iter_dir / "step_generate.json",
        gen_command,
        gen_out,
        config.force,
        [base_net, Path(config.openings)],
    )
    if hit is None and gen_axcp.exists() and not config.force:
        raise SystemExit(
            f"error: {gen_axcp} exists without a matching cached step; "
            "pass --force to regenerate"
        )
    print(f"  generate: {config.games} games, depth {config.depth}, "
          f"labels depth {config.label_depth}, {config.workers} workers")
    gen = run_cached(
        iter_dir, "generate", gen_command, gen_out, config.force, runner,
        [base_net, Path(config.openings)],
    )
    gen_stats = parse_datagen_output(gen.output)
    positions = int(gen_stats["positions"])
    if positions < 1:
        raise SystemExit("error: datagen produced no positions")
    record["generation"] = {
        **gen_stats,
        "seconds": gen.seconds,
        "games_per_second": gen_stats["games"] / gen.seconds if gen.seconds else None,
        "positions_per_second": positions / gen.seconds if gen.seconds else None,
        "command": gen.command,
        "log": str(iter_dir / "generate.log"),
    }

    # 2. Decode AXCP to BulletFormat and curate.
    decoded = iter_dir / "generated.data"
    decode = run_cached(
        iter_dir,
        "decode",
        build_decode_command(config, gen_axcp, decoded),
        [decoded],
        config.force,
        runner,
        [gen_axcp / "manifest.json"],
    )
    decoded_size = decoded.stat().st_size if decoded.exists() else 0
    record["decode"] = {
        "seconds": decode.seconds,
        "records": decoded_size // 32 if decoded_size % 32 == 0 else None,
        "command": decode.command,
        "log": str(iter_dir / "decode.log"),
    }
    if decoded_size % 32:
        raise SystemExit(f"error: decoded file {decoded} is not a multiple of 32 bytes")

    curated = iter_dir / "curated.data"
    curation_stats_path = iter_dir / "curation.json"
    curate = run_cached(
        iter_dir,
        "curate",
        build_curate_command(config, decoded, curated, curation_stats_path),
        [curated, curation_stats_path],
        config.force,
        runner,
        [decoded],
    )
    curation = json.loads(curation_stats_path.read_text(encoding="utf-8"))
    curated_positions = int(curation["output_records"])
    if curated.exists():
        file_positions = curated.stat().st_size // 32
        if file_positions != curated_positions:
            raise SystemExit(
                f"error: curated file has {file_positions} records, "
                f"stats report {curated_positions}"
            )
    record["curation"] = {
        **curation,
        "seconds": curate.seconds,
        "curated_positions": curated_positions,
        "command": curate.command,
        "log": str(iter_dir / "curate.log"),
    }

    # 3. Compute the trainer recipe from the curated position count.
    plan = compute_iteration_recipe(config, curated_positions)
    (iter_dir / "recipe.json").write_text(
        json.dumps(plan.as_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    record["recipe"] = plan.as_dict()
    record["curated_positions"] = curated_positions

    # 4. Train the next network.
    net_id = f"teacher_{config.net_format}_{config.hidden}_iter{iteration}"
    trainer_dir = iter_dir / "bullet"
    checkpoint = trainer_dir / f"{net_id}-{plan.superbatches}" / "quantised.bin"
    train = run_cached(
        iter_dir,
        "train",
        build_train_command(config, curated, trainer_dir, net_id, plan),
        [checkpoint],
        config.force,
        runner,
        [curated],
    )
    train_metrics = parse_training_output(train.output)
    if checkpoint.exists():
        train_metrics["checkpoint_bytes"] = checkpoint.stat().st_size
    train_metrics.update(
        {
            "seconds": train.seconds,
            "net_id": net_id,
            "total_positions": plan.total_positions,
            "positions_per_second": (
                plan.total_positions / train.seconds if train.seconds else None
            ),
            "command": train.command,
            "log": str(iter_dir / "train.log"),
        }
    )
    record["training"] = train_metrics
    print(
        f"  train: {plan.superbatches} superbatch(es), "
        f"{plan.total_positions} positions in {train.seconds:.1f}s"
    )

    # 5. Export the candidate network.
    candidate = iter_dir / "candidate.nnue"
    export = run_cached(
        iter_dir,
        "export",
        build_export_command(config, checkpoint, candidate),
        [candidate],
        config.force,
        runner,
        [checkpoint],
    )
    export_metrics = parse_export_output(export.output)
    if candidate.exists():
        digest = sha256_file(candidate)
        export_metrics["actual_sha256"] = digest
        if digest != export_metrics.get("sha256"):
            raise SystemExit(
                f"error: exported network hash {digest} differs from exporter "
                f"report {export_metrics.get('sha256')}"
            )
    export_metrics.update(
        {
            "seconds": export.seconds,
            "path": str(candidate),
            "command": export.command,
            "log": str(iter_dir / "export.log"),
        }
    )
    record["export"] = export_metrics

    # 6. Prepare or check the held-out deep-labeled validation set.
    overlap_stats_path = iter_dir / "val_overlap.json"
    if config.val is not None:
        val_path = Path(config.val)
        validation_set: dict[str, Any] = {
            "source": "provided",
            "path": str(val_path),
            "positions": count_positions_text(val_path),
        }
    else:
        val_path = iter_dir / "val_deep_disjoint.txt"
        val_stats_path = iter_dir / "val_deep_stats.json"
        make = run_cached(
            iter_dir,
            "make_validation",
            build_make_validation_command(
                config, curated, val_path, val_stats_path
            ),
            [val_path, val_stats_path],
            config.force,
            runner,
            [curated, Path(config.val_metadata)],
        )
        validation_set = parse_make_validation_output(make.output)
        validation_set.update(
            {
                "source": "val_deep_recipe",
                "seconds": make.seconds,
                "command": make.command,
                "log": str(iter_dir / "make_validation.log"),
            }
        )
    overlap = run_cached(
        iter_dir,
        "check_overlap",
        build_overlap_command(config, val_path, curated, overlap_stats_path),
        [],
        config.force,
        runner,
        [val_path, curated],
    )
    overlap_metrics = parse_overlap_output(overlap.output)
    validation_set["overlap"] = {
        **overlap_metrics,
        "seconds": overlap.seconds,
        "command": overlap.command,
        "log": str(iter_dir / "check_overlap.log"),
    }
    matched_lines = int(overlap_metrics.get("matched_lines", -1))
    if matched_lines != 0:
        if config.allow_validation_overlap:
            print(f"  warning: validation set shares {matched_lines} board-key lines")
        else:
            raise SystemExit(
                f"error: validation set {val_path} shares {matched_lines} lines "
                "by board key with the training data; pass --allow-validation-overlap "
                "to accept this"
            )
    record["validation_set"] = validation_set

    # 7. Validate the teacher and the candidate on the same held-out set.
    def validate_net(label: str, net: Path) -> dict[str, Any]:
        result = run_cached(
            iter_dir,
            f"validate_{label}",
            build_validate_command(config, net, val_path),
            [],
            config.force,
            runner,
            [net, val_path],
        )
        metrics = parse_validate_output(result.output)
        metrics.update(
            {
                "net": str(net),
                "seconds": result.seconds,
                "command": result.command,
                "log": str(iter_dir / f"validate_{label}.log"),
            }
        )
        if net.exists():
            metrics["sha256"] = sha256_file(net)
        return metrics

    base_validation = validate_net("base", base_net)
    candidate_validation = validate_net("candidate", candidate)
    record["validation"] = {
        "base": base_validation,
        "candidate": candidate_validation,
    }
    print(
        "  validation: base loss={:.6f} mae={:.2f} | candidate loss={:.6f} "
        "mae={:.2f}".format(
            float(base_validation.get("loss_nonmate", float("nan"))),
            float(base_validation.get("cp_mae_nonmate", float("nan"))),
            float(candidate_validation.get("loss_nonmate", float("nan"))),
            float(candidate_validation.get("cp_mae_nonmate", float("nan"))),
        )
    )

    # 8. Run the tactics gate against the candidate network.
    root = Path(config.root) if hasattr(config, "root") else ROOT
    tactics_tool = resolve_tactics_tool(config.tactics_tool, root)
    if not tactics_tool.is_file():
        raise SystemExit(f"error: tactics tool not found: {tactics_tool}")
    tactics_result = run_cached(
        iter_dir,
        "tactics",
        build_tactics_command(config, candidate, tactics_tool),
        [],
        config.force,
        runner,
        [candidate, Path(config.arsenic), tactics_tool],
        allow_failure=True,
    )
    tactics_metrics = parse_tactics_output(tactics_result.output)
    tactics_passed = (
        bool(tactics_metrics.get("passed")) and tactics_result.returncode == 0
    )
    tactics_metrics.update(
        {
            "passed": tactics_passed,
            "verdict": "passed" if tactics_passed else "failed",
            "returncode": tactics_result.returncode,
            "engine": str(config.arsenic),
            "eval_file": str(candidate),
            "depth": int(config.tactics_depth),
            "timeout": float(config.tactics_timeout),
            "tool": str(tactics_tool),
            "seconds": tactics_result.seconds,
            "command": tactics_result.command,
            "log": str(iter_dir / "tactics.log"),
        }
    )
    record["tactics"] = tactics_metrics
    print(
        f"  tactics: {'PASS' if tactics_passed else 'FAIL'}"
        f" ({tactics_metrics.get('passed_positions', 0)} passed, "
        f"{tactics_metrics.get('failed', len(tactics_metrics['failed_positions']))} "
        "failed)"
    )

    # 9. Run the STC match gate against the teacher.
    gate_tool, _is_gate_py = resolve_gate_tool(config.gate_tool, root)
    match = run_cached(
        iter_dir,
        "match",
        build_match_command(config, candidate, base_net, gate_tool),
        [],
        config.force,
        runner,
        [candidate, base_net, Path(config.arsenic)],
    )
    match_metrics = parse_match_output(match.output)
    sprt = match_metrics.get("sprt")
    decision = sprt["decision"] if sprt else "no_sprt"
    match_passed = decision == "accept_h1"
    promoted = match_passed and tactics_passed
    match_metrics.update(
        {
            "verdict": "promoted" if promoted else "rejected",
            "decision": decision,
            "match_passed": match_passed,
            "tactics_passed": tactics_passed,
            "gate_tool": str(gate_tool),
            "seconds": match.seconds,
            "command": match.command,
            "log": str(iter_dir / "match.log"),
        }
    )
    record["match"] = match_metrics
    next_base = candidate if promoted else base_net
    record["promoted"] = promoted
    record["next_base_net"] = str(next_base)
    print(
        f"  match: {match_metrics.get('games')} games, "
        f"score {match_metrics.get('score_fraction')}, "
        f"elo {match_metrics.get('elo')}, decision {decision}, "
        f"{'promoted' if promoted else 'kept teacher'}"
    )

    (iter_dir / "iteration.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--work-dir", type=Path,
                        default=ROOT / "build" / "nnue" / "teacher")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--base-net", type=Path,
                        default=ROOT / "build" / "nnue" / "arsenic.nnue")
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--games", type=int, default=6000)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--label-depth", type=int, default=6)
    parser.add_argument("--label-interval", type=int, default=1)
    parser.add_argument("--positions-per-game", type=int, default=32)
    parser.add_argument("--skip-plies", type=int, default=8)
    parser.add_argument("--random-plies", type=int, default=8)
    parser.add_argument("--random-move-permille", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--openings", type=Path,
                        default=ROOT / "tools" / "openings_random.txt")
    parser.add_argument("--shuffle-seed", type=int, default=1)

    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--buckets", type=int, default=8)
    parser.add_argument("--format", dest="net_format", choices=("v4", "v5"),
                        default="v4")
    parser.add_argument("--king-buckets", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--lr", default="0.001")
    parser.add_argument("--final-lr", default="0.00001")
    parser.add_argument("--eval-scale", default="400")
    parser.add_argument("--wdl", default="0.0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--profile", choices=("default", "low-data"),
                        default="low-data")
    parser.add_argument("--target-positions", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=100)

    parser.add_argument("--val", type=Path, default=None,
                        help="fixed held-out FEN | score | result file")
    parser.add_argument("--val-metadata", type=Path,
                        default=NNUE_DIR / "val_deep.json")
    parser.add_argument("--allow-validation-overlap", action="store_true")

    parser.add_argument("--tc", default="5+0.05")
    parser.add_argument("--match-games", type=int, default=200)
    parser.add_argument("--match-parallel", type=int, default=2)
    parser.add_argument("--engine-threads", type=int, default=1)
    parser.add_argument("--sprt", nargs=2, type=float, default=[0.0, 10.0])
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--match-seed", type=int, default=1)
    parser.add_argument("--match-openings", type=Path, default=None)
    parser.add_argument("--gate-tool", type=Path, default=None)
    parser.add_argument("--tactics-tool", type=Path, default=None)
    parser.add_argument("--tactics-depth", type=int, default=12)
    parser.add_argument("--tactics-timeout", type=float, default=30.0)
    parser.add_argument("--stop-on-gate-fail", action="store_true")

    parser.add_argument("--python", default=default_python())
    parser.add_argument("--datagen", type=Path,
                        default=ROOT / "build" / "datagen" / f"datagen{EXE}")
    parser.add_argument("--axcp", type=Path,
                        default=ROOT / "build" / "axcp" / f"axcp{EXE}")
    parser.add_argument("--bullet", type=Path,
                        default=ROOT / "tools" / "nnue" / "bullet" / "target"
                        / "release" / f"arsenic-bullet{EXE}")
    parser.add_argument("--arsenic", type=Path,
                        default=ROOT / "build" / "arsenic" / f"arsenic{EXE}")
    parser.add_argument("--force", action="store_true",
                        help="discard cached steps and regenerate the iteration")
    return parser


def validate_config(config: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if config.iterations < 1:
        parser.error("--iterations must be positive")
    if config.games < 1:
        parser.error("--games must be positive")
    if config.depth < 1:
        parser.error("--depth must be positive")
    if config.label_depth < 0:
        parser.error("--label-depth must be non-negative")
    if config.label_interval < 1:
        parser.error("--label-interval must be positive")
    if config.workers < 1:
        parser.error("--workers must be positive")
    if config.threads < 1:
        parser.error("--threads must be positive")
    if config.hidden < 1 or config.hidden > 1024:
        parser.error("--hidden must be in 1..1024")
    if config.buckets < 1 or config.buckets > 8:
        parser.error("--buckets must be in 1..8")
    if config.target_positions is not None and config.profile == "low-data":
        parser.error("--target-positions cannot be combined with --profile low-data")
    if config.match_games < 1:
        parser.error("--match-games must be positive")
    if config.match_parallel < 1:
        parser.error("--match-parallel must be positive")
    if len(config.sprt) != 2 or config.sprt[0] >= config.sprt[1]:
        parser.error("--sprt requires ELO0 < ELO1")
    if not 0.0 < config.alpha < 1.0 or not 0.0 < config.beta < 1.0:
        parser.error("--alpha and --beta must be between 0 and 1")
    if config.tactics_depth < 1:
        parser.error("--tactics-depth must be positive")
    if config.tactics_timeout <= 0:
        parser.error("--tactics-timeout must be positive")
    if not Path(config.base_net).is_file():
        parser.error(f"base network not found: {config.base_net}")
    if config.val is not None and not Path(config.val).is_file():
        parser.error(f"validation file not found: {config.val}")


def run_loop(
    config: argparse.Namespace, runner: Runner | None = None
) -> dict[str, Any]:
    work_dir = Path(config.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    initial_base = Path(config.base_net)
    base_net = initial_base
    iterations: list[dict[str, Any]] = []
    for iteration in range(config.iterations):
        record = run_iteration(config, iteration, base_net, runner)
        iterations.append(record)
        base_net = Path(record["next_base_net"])
        if not record["promoted"] and config.stop_on_gate_fail:
            break
    summary = {
        "initial_base_net": str(initial_base),
        "final_base_net": str(base_net),
        "config": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(config).items()
        },
        "iterations": iterations,
    }
    summary_path = work_dir / "teacher_loop.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {summary_path}")
    print(f"final teacher: {base_net}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    config = parser.parse_args(argv)
    validate_config(config, parser)
    run_loop(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
