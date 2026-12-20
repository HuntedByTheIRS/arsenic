"""NNUE training state, weight aggregation, quantization, and publishing."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np

INPUTS = 768
MAX_HIDDEN = 512
WEIGHT_SCALE = 1024
ACTIVATION_SHIFT = 5
ACTIVATION_LIMIT = 127
ACTIVATION_SCALE = WEIGHT_SCALE >> ACTIVATION_SHIFT
OUTPUT_WEIGHT_SHIFT = 10
OUTPUT_SHIFT = ACTIVATION_SHIFT + OUTPUT_WEIGHT_SHIFT
MAX_WEIGHT = 32767
MIN_WEIGHT = -32768
MAX_OUTPUT_BIAS = 2**31 - 1
MIN_OUTPUT_BIAS = -(2**31)
MAGIC = b"TROXNNUE"
FORMAT_VERSION = 2
SUPPORTED_FORMAT_VERSIONS = (1, 2)

WEIGHT_KEYS = (
    "feature_weights",
    "feature_bias",
    "output_weights",
    "output_bias",
)
PIECE_CHARS = set("PNBRQKpnbrqk")
RESULT_TOKENS = {
    "1-0": 1.0,
    "0-1": 0.0,
    "1/2-1/2": 0.5,
    "draw": 0.5,
}


class NnueError(ValueError):
    pass


def parse_result(token: str) -> float:
    key = token.strip().lower()
    if key in RESULT_TOKENS:
        return RESULT_TOKENS[key]
    try:
        value = float(key)
    except ValueError as error:
        raise NnueError(f"invalid result '{token}'") from error
    if not 0.0 <= value <= 1.0:
        raise NnueError(f"result out of range '{token}'")
    return value


def split_line(line: str) -> tuple[str, str]:
    if "|" in line:
        fen, result = line.split("|", 1)
        return fen.strip(), result.strip()
    if "\t" in line:
        fen, result = line.split("\t", 1)
        return fen.strip(), result.strip()
    fields = line.split()
    if len(fields) < 7:
        raise NnueError("expected a FEN followed by a result")
    return " ".join(fields[:-1]), fields[-1]


def validate_fen(fen: str) -> None:
    fields = fen.split()
    if len(fields) < 2 or fields[1] not in ("w", "b"):
        raise NnueError("FEN needs a board and side to move")
    ranks = fields[0].split("/")
    if len(ranks) != 8:
        raise NnueError("FEN board needs eight ranks")
    pieces = 0
    for rank in ranks:
        files = 0
        for character in rank:
            if character.isdigit():
                value = int(character)
                if value < 1 or value > 8:
                    raise NnueError("invalid FEN rank digit")
                files += value
            elif character in PIECE_CHARS:
                files += 1
                pieces += 1
            else:
                raise NnueError(f"invalid FEN character '{character}'")
        if files != 8:
            raise NnueError("FEN rank does not cover eight files")
    if pieces == 0:
        raise NnueError("FEN board has no pieces")
    if pieces > 32:
        raise NnueError("FEN board has more than 32 pieces")


def validate_dataset_line(line: str) -> str:
    text = line.strip()
    if not text or text.startswith("#"):
        raise NnueError("empty or comment line")
    fen, result_token = split_line(text)
    validate_fen(fen)
    parse_result(result_token)
    return text


def clean_dataset(text: str, max_positions: int | None = None) -> list[str]:
    lines: list[str] = []
    for line_number, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            lines.append(validate_dataset_line(stripped))
        except NnueError as error:
            raise NnueError(f"line {line_number}: {error}") from error
        if max_positions is not None and len(lines) >= max_positions:
            break
    return lines


def init_weights(hidden: int, seed: int) -> dict[str, np.ndarray]:
    if not 1 <= hidden <= MAX_HIDDEN:
        raise NnueError(f"hidden must be between 1 and {MAX_HIDDEN}")
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    feature_weights = rng.normal(
        0.0, 1.0 / math.sqrt(INPUTS), size=(INPUTS, hidden)
    ).astype(np.float32)
    feature_bias = np.zeros(hidden, dtype=np.float32)
    bound = 1.0 / math.sqrt(hidden)
    output_weights = rng.uniform(-bound, bound, size=(hidden,)).astype(np.float32)
    output_bias = np.zeros(1, dtype=np.float32)
    return validate_weights(
        {
            "feature_weights": feature_weights,
            "feature_bias": feature_bias,
            "output_weights": output_weights,
            "output_bias": output_bias,
        }
    )


def validate_weights(arrays: dict[str, Any]) -> dict[str, np.ndarray]:
    if not isinstance(arrays, dict):
        raise NnueError("weights must be an array mapping")
    for key in WEIGHT_KEYS:
        if key not in arrays:
            raise NnueError(f"weights are missing {key}")
    feature_weights = np.asarray(arrays["feature_weights"])
    if feature_weights.ndim != 2 or feature_weights.shape[0] != INPUTS:
        raise NnueError("feature_weights must have shape [768, hidden]")
    hidden = int(feature_weights.shape[1])
    if not 1 <= hidden <= MAX_HIDDEN:
        raise NnueError(f"hidden must be between 1 and {MAX_HIDDEN}")
    feature_bias = np.asarray(arrays["feature_bias"]).reshape(-1)
    output_weights = np.asarray(arrays["output_weights"]).reshape(-1)
    output_bias = np.asarray(arrays["output_bias"]).reshape(-1)
    if feature_bias.shape != (hidden,):
        raise NnueError("feature_bias has the wrong shape")
    if output_weights.shape != (hidden,):
        raise NnueError("output_weights has the wrong shape")
    if output_bias.shape != (1,):
        raise NnueError("output_bias has the wrong shape")
    result = {
        "feature_weights": np.ascontiguousarray(feature_weights, dtype=np.float32),
        "feature_bias": np.ascontiguousarray(feature_bias, dtype=np.float32),
        "output_weights": np.ascontiguousarray(output_weights, dtype=np.float32),
        "output_bias": np.ascontiguousarray(output_bias, dtype=np.float32),
    }
    for key, value in result.items():
        if not np.all(np.isfinite(value)):
            raise NnueError(f"{key} contains a non-finite value")
    return result


def weights_hidden(weights: dict[str, np.ndarray]) -> int:
    return int(weights["feature_weights"].shape[1])


def save_weights(path: Path, weights: dict[str, np.ndarray]) -> str:
    normalized = validate_weights(weights)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as stream:
            np.savez_compressed(stream, **normalized)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return sha256_file(path)


def load_weights(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
    except (OSError, ValueError) as error:
        raise NnueError(f"cannot load weights: {error}") from error
    return validate_weights(arrays)


def load_weights_bytes(data: bytes) -> dict[str, np.ndarray]:
    import io

    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
    except (OSError, ValueError, EOFError) as error:
        raise NnueError(f"cannot read weight archive: {error}") from error
    return validate_weights(arrays)


def average_weights(
    entries: Iterable[tuple[dict[str, np.ndarray], float]]
) -> dict[str, np.ndarray]:
    total = 0.0
    accumulators: dict[str, np.ndarray] | None = None
    hidden: int | None = None
    for weights, weight in entries:
        value = float(weight)
        if value <= 0 or not math.isfinite(value):
            continue
        if hidden is None:
            hidden = weights_hidden(weights)
            accumulators = {
                key: np.zeros_like(weights[key], dtype=np.float64)
                for key in WEIGHT_KEYS
            }
        elif weights_hidden(weights) != hidden:
            raise NnueError("submission hidden sizes do not match")
        assert accumulators is not None
        for key in WEIGHT_KEYS:
            accumulators[key] += weights[key].astype(np.float64) * value
        total += value
    if accumulators is None or total <= 0:
        raise NnueError("no weights to average")
    return validate_weights(
        {key: accumulators[key] / total for key in WEIGHT_KEYS}
    )


def quantize_weights(
    weights: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, dict[str, int]]:
    normalized = validate_weights(weights)

    def quantize_array(values: np.ndarray) -> tuple[np.ndarray, int]:
        scaled = np.rint(values.astype(np.float64) * WEIGHT_SCALE)
        clipped = np.clip(scaled, MIN_WEIGHT, MAX_WEIGHT)
        saturated = int(np.count_nonzero(scaled != clipped))
        return clipped.astype(np.int16), saturated

    w1_q, sat_w1 = quantize_array(normalized["feature_weights"])
    b1_q, sat_b1 = quantize_array(normalized["feature_bias"])
    w2_q, sat_w2 = quantize_array(normalized["output_weights"])
    b2 = float(normalized["output_bias"][0])
    b2_scaled = float(np.rint(b2 * ACTIVATION_SCALE * WEIGHT_SCALE))
    b2_q = int(np.clip(b2_scaled, MIN_OUTPUT_BIAS, MAX_OUTPUT_BIAS))
    sat_b2 = int(b2_scaled != b2_q)
    return (
        w1_q,
        b1_q,
        w2_q,
        b2_q,
        {
            "feature_weights": sat_w1,
            "feature_bias": sat_b1,
            "output_weights": sat_w2,
            "output_bias": sat_b2,
        },
    )


def fnv1a32(data: bytes) -> int:
    digest = 2166136261
    for byte in data:
        digest = ((digest ^ byte) * 16777619) & 0xFFFFFFFF
    return digest


def serialize_nnue(weights: dict[str, np.ndarray]) -> tuple[bytes, dict[str, int]]:
    w1_q, b1_q, w2_q, b2_q, saturation = quantize_weights(weights)
    hidden = int(w1_q.shape[1])
    header = MAGIC + struct.pack("<III", FORMAT_VERSION, INPUTS, hidden)
    payload = (
        header
        + w1_q.astype("<i2").tobytes(order="C")
        + b1_q.astype("<i2").tobytes(order="C")
        + w2_q.astype("<i2").tobytes(order="C")
        + struct.pack("<i", b2_q)
    )
    return payload + struct.pack("<I", fnv1a32(payload)), saturation


def parse_nnue_bytes(data: bytes) -> dict[str, np.ndarray]:
    if len(data) < 28 or data[:8] != MAGIC:
        raise NnueError("file is not a TROXNNUE network")
    version, inputs, hidden = struct.unpack_from("<III", data, 8)
    if version not in SUPPORTED_FORMAT_VERSIONS:
        raise NnueError(f"unsupported TROXNNUE format version {version}")
    if inputs != INPUTS:
        raise NnueError(f"network has {inputs} inputs, expected {INPUTS}")
    if not 1 <= hidden <= MAX_HIDDEN:
        raise NnueError(f"hidden size must be between 1 and {MAX_HIDDEN}")
    expected = 28 + 2 * hidden * (INPUTS + 2)
    if len(data) != expected:
        raise NnueError(f"network size {len(data)} does not match hidden size {hidden}")
    checksum = struct.unpack_from("<I", data, len(data) - 4)[0]
    if checksum != fnv1a32(data[:-4]):
        raise NnueError("network checksum does not match")
    offset = 20
    w1 = (
        np.frombuffer(data, dtype="<i2", count=INPUTS * hidden, offset=offset)
        .reshape((INPUTS, hidden))
        .astype(np.float32)
        / float(WEIGHT_SCALE)
    )
    offset += INPUTS * hidden * 2
    b1 = (
        np.frombuffer(data, dtype="<i2", count=hidden, offset=offset)
        .astype(np.float32)
        / float(WEIGHT_SCALE)
    )
    offset += hidden * 2
    w2 = (
        np.frombuffer(data, dtype="<i2", count=hidden, offset=offset)
        .astype(np.float32)
        / float(WEIGHT_SCALE)
    )
    offset += hidden * 2
    b2_scaled = int(np.frombuffer(data, dtype="<i4", count=1, offset=offset)[0])
    b2 = np.array(
        [b2_scaled / float(ACTIVATION_SCALE * WEIGHT_SCALE)], dtype=np.float32
    )
    return validate_weights(
        {
            "feature_weights": w1,
            "feature_bias": b1,
            "output_weights": w2,
            "output_bias": b2,
        }
    )


def write_nnue(path: Path, weights: dict[str, np.ndarray]) -> tuple[str, dict[str, int]]:
    blob, saturation = serialize_nnue(weights)
    write_bytes_atomic(path, blob)
    return hashlib.sha256(blob).hexdigest(), saturation


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def write_text_atomic(path: Path, text: str) -> None:
    write_bytes_atomic(path, text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def parse_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def build_manifest(
    *,
    version: int,
    hidden: int,
    dataset_positions: int,
    submissions: int,
    train_loss: float | None,
    avg_seconds: float | None,
    nnue_sha256: str,
    nnue_size: int,
    weights_sha256: str,
    weights_size: int,
    saturation: dict[str, int],
    contributors: list[str],
    created_at: float,
    public_url: str,
    status: str,
    validation_loss: float | None = None,
    quantized_loss: float | None = None,
    source_submission: int | None = None,
    promoted_by: str | None = None,
) -> dict[str, Any]:
    base = public_url.rstrip("/")
    manifest: dict[str, Any] = {
        "format": "TROXNNUE",
        "format_version": FORMAT_VERSION,
        "version": int(version),
        "hidden": int(hidden),
        "dataset_positions": int(dataset_positions),
        "submissions": int(submissions),
        "train_loss": train_loss,
        "avg_seconds": avg_seconds,
        "created_at": created_at,
        "status": status,
        "contributors": contributors,
        "saturation": saturation,
        "files": {
            "nnue": f"{base}/arsenic.nnue",
            "nnue_versioned": f"{base}/arsenic-v{int(version)}.nnue",
            "weights": f"{base}/weights-v{int(version)}.npz",
            "manifest": f"{base}/manifest.json",
        },
        "sha256": {
            "nnue": nnue_sha256,
            "weights": weights_sha256,
        },
        "bytes": {
            "nnue": int(nnue_size),
            "weights": int(weights_size),
        },
    }
    if validation_loss is not None:
        manifest["validation_loss"] = validation_loss
    if quantized_loss is not None:
        manifest["quantized_loss"] = quantized_loss
    if source_submission is not None:
        manifest["source_submission"] = int(source_submission)
    if promoted_by is not None:
        manifest["promoted_by"] = promoted_by
    return manifest
