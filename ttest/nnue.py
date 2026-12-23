"""TROXNNUE validation, quantization, and publishing helpers."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

INPUTS = 768
MAX_HIDDEN = 1024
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
SUPPORTED_FORMAT_VERSIONS = (1, 2, 4, 5)
V4_ACTIVATION_LIMIT = 255
V4_OUTPUT_WEIGHT_SCALE = 64
V4_MAX_OUTPUT_BUCKETS = 8
V4_EVAL_SCALE_Q8 = 400 * 256
V5_MAX_KING_BUCKETS = 16
V5_KING_BUCKET_LAYOUT_SIZE = 32
V5_HEADER_SIZE = 64

WEIGHT_KEYS = (
    "feature_weights",
    "feature_bias",
    "output_weights",
    "output_bias",
)
V4_WEIGHT_KEYS = (
    "feature_weights",
    "feature_bias",
    "output_weights",
    "output_biases",
)
SATURATION_KEYS = (
    "feature_weights",
    "feature_bias",
    "output_weights",
    "output_bias",
    "output_biases",
)


class NnueError(ValueError):
    pass


def _metadata_int(arrays: dict[str, Any], key: str, default: int) -> int:
    value = arrays.get(key)
    if value is None:
        return default
    try:
        return int(np.asarray(value).reshape(-1)[0])
    except (IndexError, TypeError, ValueError) as error:
        raise NnueError(f"{key} must be an integer") from error


def network_format_version(weights: dict[str, Any]) -> int:
    if "format_version" in weights:
        version = _metadata_int(weights, "format_version", FORMAT_VERSION)
    elif "output_biases" in weights:
        version = 4
    else:
        version = FORMAT_VERSION
    if version not in SUPPORTED_FORMAT_VERSIONS:
        raise NnueError(f"unsupported TROXNNUE format version {version}")
    return version


def weights_hidden(weights: dict[str, np.ndarray]) -> int:
    return int(weights["feature_weights"].shape[1])


def network_output_buckets(weights: dict[str, Any]) -> int:
    if network_format_version(weights) in (4, 5):
        default = (
            int(np.asarray(weights["output_weights"]).shape[0])
            if np.asarray(weights["output_weights"]).ndim == 2
            else 1
        )
        return _metadata_int(weights, "output_buckets", default)
    return 1


def network_eval_scale_q8(weights: dict[str, Any]) -> int:
    if network_format_version(weights) not in (4, 5):
        return V4_EVAL_SCALE_Q8
    return _metadata_int(weights, "eval_scale_q8", V4_EVAL_SCALE_Q8)


def network_king_buckets(weights: dict[str, Any]) -> int:
    if network_format_version(weights) != 5:
        return 1
    feature_weights = np.asarray(weights["feature_weights"])
    default = (
        int(feature_weights.shape[0]) // INPUTS
        if feature_weights.ndim == 2
        and feature_weights.shape[0] > 0
        and feature_weights.shape[0] % INPUTS == 0
        else 1
    )
    return _metadata_int(weights, "king_buckets", default)


def uniform_king_bucket_layout(king_buckets: int) -> list[int]:
    return [
        index * king_buckets // V5_KING_BUCKET_LAYOUT_SIZE
        for index in range(V5_KING_BUCKET_LAYOUT_SIZE)
    ]


def network_king_bucket_layout(weights: dict[str, Any]) -> list[int]:
    if network_format_version(weights) != 5:
        return [0] * V5_KING_BUCKET_LAYOUT_SIZE
    king_buckets = network_king_buckets(weights)
    raw = weights.get("king_bucket_layout")
    if raw is None:
        layout = uniform_king_bucket_layout(king_buckets)
    else:
        values = np.asarray(raw).reshape(-1)
        if values.shape != (V5_KING_BUCKET_LAYOUT_SIZE,):
            raise NnueError(
                f"king bucket layout must have {V5_KING_BUCKET_LAYOUT_SIZE} entries"
            )
        try:
            layout = [int(value) for value in values]
        except (TypeError, ValueError) as error:
            raise NnueError("king bucket layout must contain integers") from error
    if any(entry < 0 or entry >= king_buckets for entry in layout):
        raise NnueError("king bucket layout entry is out of range")
    if set(layout) != set(range(king_buckets)):
        raise NnueError("king bucket layout must use every king bucket")
    return layout


def init_weights(
    hidden: int,
    seed: int,
    *,
    version: int = 2,
    output_buckets: int = V4_MAX_OUTPUT_BUCKETS,
    eval_scale_q8: int = V4_EVAL_SCALE_Q8,
    king_buckets: int = 8,
    bucket_layout: list[int] | None = None,
) -> dict[str, np.ndarray]:
    if not 1 <= hidden <= MAX_HIDDEN:
        raise NnueError(f"hidden must be between 1 and {MAX_HIDDEN}")
    if version not in SUPPORTED_FORMAT_VERSIONS:
        raise NnueError(f"unsupported TROXNNUE format version {version}")
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    feature_bias = np.zeros(hidden, dtype=np.float32)
    bound = 1.0 / math.sqrt(hidden)
    if version in (4, 5):
        if not 1 <= output_buckets <= V4_MAX_OUTPUT_BUCKETS:
            raise NnueError(
                f"output buckets must be between 1 and {V4_MAX_OUTPUT_BUCKETS}"
            )
        if eval_scale_q8 <= 0:
            raise NnueError("eval_scale_q8 must be positive")
        if version == 5:
            if not 1 <= king_buckets <= V5_MAX_KING_BUCKETS:
                raise NnueError(
                    f"king buckets must be between 1 and {V5_MAX_KING_BUCKETS}"
                )
            layout = (
                list(bucket_layout)
                if bucket_layout is not None
                else uniform_king_bucket_layout(king_buckets)
            )
            feature_buckets = king_buckets
        else:
            king_buckets = 1
            layout = None
            feature_buckets = 1
        feature_weights = rng.normal(
            0.0, 1.0 / math.sqrt(INPUTS), size=(INPUTS * feature_buckets, hidden)
        ).astype(np.float32)
        output_weights = rng.uniform(
            -bound, bound, size=(output_buckets, 2 * hidden)
        ).astype(np.float32)
        output_biases = np.zeros(output_buckets, dtype=np.float32)
        arrays: dict[str, Any] = {
            "feature_weights": feature_weights,
            "feature_bias": feature_bias,
            "output_weights": output_weights,
            "output_biases": output_biases,
            "format_version": np.array(version, dtype=np.int32),
            "output_buckets": np.array(output_buckets, dtype=np.int32),
            "eval_scale_q8": np.array(eval_scale_q8, dtype=np.int32),
        }
        if version == 5:
            arrays["king_buckets"] = np.array(king_buckets, dtype=np.int32)
            arrays["king_bucket_layout"] = np.array(layout, dtype=np.int32)
        return validate_weights(arrays)
    feature_weights = rng.normal(
        0.0, 1.0 / math.sqrt(INPUTS), size=(INPUTS, hidden)
    ).astype(np.float32)
    output_weights = rng.uniform(-bound, bound, size=(hidden,)).astype(np.float32)
    output_bias = np.zeros(1, dtype=np.float32)
    return validate_weights(
        {
            "feature_weights": feature_weights,
            "feature_bias": feature_bias,
            "output_weights": output_weights,
            "output_bias": output_bias,
            "format_version": np.array(version, dtype=np.int32),
        }
    )


def validate_weights(arrays: dict[str, Any]) -> dict[str, np.ndarray]:
    if not isinstance(arrays, dict):
        raise NnueError("weights must be an array mapping")
    version = network_format_version(arrays)
    keys = V4_WEIGHT_KEYS if version in (4, 5) else WEIGHT_KEYS
    for key in keys:
        if key not in arrays:
            raise NnueError(f"weights are missing {key}")
    feature_weights = np.asarray(arrays["feature_weights"])
    if version == 5:
        if "king_buckets" in arrays:
            king_buckets = _metadata_int(arrays, "king_buckets", 1)
        else:
            king_buckets = network_king_buckets(arrays)
        if not 1 <= king_buckets <= V5_MAX_KING_BUCKETS:
            raise NnueError(
                f"king buckets must be between 1 and {V5_MAX_KING_BUCKETS}"
            )
        if (
            feature_weights.ndim != 2
            or feature_weights.shape[0] != INPUTS * king_buckets
        ):
            raise NnueError(
                "feature_weights must have shape [768 * king_buckets, hidden]"
            )
        feature_buckets = king_buckets
    else:
        if feature_weights.ndim != 2 or feature_weights.shape[0] != INPUTS:
            raise NnueError("feature_weights must have shape [768, hidden]")
        feature_buckets = 1
    hidden = int(feature_weights.shape[1])
    if not 1 <= hidden <= MAX_HIDDEN:
        raise NnueError(f"hidden must be between 1 and {MAX_HIDDEN}")
    feature_bias = np.asarray(arrays["feature_bias"]).reshape(-1)
    if feature_bias.shape != (hidden,):
        raise NnueError("feature_bias has the wrong shape")
    result: dict[str, np.ndarray] = {
        "feature_weights": np.ascontiguousarray(feature_weights, dtype=np.float32),
        "feature_bias": np.ascontiguousarray(feature_bias, dtype=np.float32),
        "format_version": np.array(version, dtype=np.int32),
    }
    if version in (4, 5):
        buckets = network_output_buckets(arrays)
        if not 1 <= buckets <= V4_MAX_OUTPUT_BUCKETS:
            raise NnueError(
                f"output buckets must be between 1 and {V4_MAX_OUTPUT_BUCKETS}"
            )
        eval_scale_q8 = network_eval_scale_q8(arrays)
        if eval_scale_q8 <= 0:
            raise NnueError("eval_scale_q8 must be positive")
        output_weights = np.asarray(arrays["output_weights"])
        if output_weights.shape != (buckets, 2 * hidden):
            raise NnueError("output_weights has the wrong shape")
        output_biases = np.asarray(arrays["output_biases"]).reshape(-1)
        if output_biases.shape != (buckets,):
            raise NnueError("output_biases has the wrong shape")
        result.update(
            {
                "output_weights": np.ascontiguousarray(output_weights, dtype=np.float32),
                "output_biases": np.ascontiguousarray(output_biases, dtype=np.float32),
                "output_buckets": np.array(buckets, dtype=np.int32),
                "eval_scale_q8": np.array(eval_scale_q8, dtype=np.int32),
            }
        )
        if version == 5:
            layout = network_king_bucket_layout(arrays)
            result["king_buckets"] = np.array(feature_buckets, dtype=np.int32)
            result["king_bucket_layout"] = np.array(layout, dtype=np.int32)
    else:
        output_weights = np.asarray(arrays["output_weights"]).reshape(-1)
        output_bias = np.asarray(arrays["output_bias"]).reshape(-1)
        if output_weights.shape != (hidden,):
            raise NnueError("output_weights has the wrong shape")
        if output_bias.shape != (1,):
            raise NnueError("output_bias has the wrong shape")
        result.update(
            {
                "output_weights": np.ascontiguousarray(output_weights, dtype=np.float32),
                "output_bias": np.ascontiguousarray(output_bias, dtype=np.float32),
            }
        )
    for key in ("feature_weights", "feature_bias", "output_weights"):
        if not np.all(np.isfinite(result[key])):
            raise NnueError(f"{key} contains a non-finite value")
    if version in (4, 5):
        if not np.all(np.isfinite(result["output_biases"])):
            raise NnueError("output_biases contains a non-finite value")
    elif not np.all(np.isfinite(result["output_bias"])):
        raise NnueError("output_bias contains a non-finite value")
    return result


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
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
    except (OSError, ValueError, EOFError) as error:
        raise NnueError(f"cannot read weight archive: {error}") from error
    return validate_weights(arrays)


def _quantize(
    values: np.ndarray, scale: float, low: int, high: int
) -> tuple[np.ndarray, int]:
    scaled = np.rint(np.asarray(values, dtype=np.float64) * scale)
    clipped = np.clip(scaled, low, high)
    saturated = int(np.count_nonzero(scaled != clipped))
    dtype = np.int16 if low >= -32768 and high <= 32767 else np.int32
    return clipped.astype(dtype), saturated


def fnv1a32(data: bytes) -> int:
    digest = 2166136261
    for byte in data:
        digest = ((digest ^ byte) * 16777619) & 0xFFFFFFFF
    return digest


def serialize_nnue(weights: dict[str, np.ndarray]) -> tuple[bytes, dict[str, int]]:
    normalized = validate_weights(weights)
    version = network_format_version(normalized)
    hidden = weights_hidden(normalized)
    if version in (4, 5):
        buckets = network_output_buckets(normalized)
        eval_scale_q8 = network_eval_scale_q8(normalized)
        w1_q, sat_w1 = _quantize(
            normalized["feature_weights"], V4_ACTIVATION_LIMIT, MIN_WEIGHT, MAX_WEIGHT
        )
        b1_q, sat_b1 = _quantize(
            normalized["feature_bias"], V4_ACTIVATION_LIMIT, MIN_WEIGHT, MAX_WEIGHT
        )
        w2_q, sat_w2 = _quantize(
            normalized["output_weights"],
            V4_OUTPUT_WEIGHT_SCALE,
            MIN_WEIGHT,
            MAX_WEIGHT,
        )
        b2_q, sat_b2 = _quantize(
            normalized["output_biases"],
            V4_ACTIVATION_LIMIT * V4_OUTPUT_WEIGHT_SCALE,
            MIN_OUTPUT_BIAS,
            MAX_OUTPUT_BIAS,
        )
        if version == 5:
            king_buckets = network_king_buckets(normalized)
            layout = network_king_bucket_layout(normalized)
            header = MAGIC + struct.pack(
                "<IIIIII", 5, INPUTS, hidden, buckets, eval_scale_q8, king_buckets
            ) + bytes(layout)
        else:
            header = MAGIC + struct.pack(
                "<IIIII", 4, INPUTS, hidden, buckets, eval_scale_q8
            )
        payload = (
            header
            + w1_q.astype("<i2").tobytes(order="C")
            + b1_q.astype("<i2").tobytes(order="C")
            + w2_q.astype("<i2").tobytes(order="C")
            + b2_q.astype("<i4").tobytes(order="C")
        )
        saturation = {
            "feature_weights": sat_w1,
            "feature_bias": sat_b1,
            "output_weights": sat_w2,
            "output_biases": sat_b2,
        }
        return payload + struct.pack("<I", fnv1a32(payload)), saturation
    w1_q, sat_w1 = _quantize(
        normalized["feature_weights"], WEIGHT_SCALE, MIN_WEIGHT, MAX_WEIGHT
    )
    b1_q, sat_b1 = _quantize(
        normalized["feature_bias"], WEIGHT_SCALE, MIN_WEIGHT, MAX_WEIGHT
    )
    w2_q, sat_w2 = _quantize(
        normalized["output_weights"], WEIGHT_SCALE, MIN_WEIGHT, MAX_WEIGHT
    )
    b2_scaled = float(
        np.rint(float(normalized["output_bias"][0]) * ACTIVATION_SCALE * WEIGHT_SCALE)
    )
    b2_q = int(np.clip(b2_scaled, MIN_OUTPUT_BIAS, MAX_OUTPUT_BIAS))
    sat_b2 = int(b2_scaled != b2_q)
    header = MAGIC + struct.pack("<III", version, INPUTS, hidden)
    payload = (
        header
        + w1_q.astype("<i2").tobytes(order="C")
        + b1_q.astype("<i2").tobytes(order="C")
        + w2_q.astype("<i2").tobytes(order="C")
        + struct.pack("<i", b2_q)
    )
    saturation = {
        "feature_weights": sat_w1,
        "feature_bias": sat_b1,
        "output_weights": sat_w2,
        "output_bias": sat_b2,
    }
    return payload + struct.pack("<I", fnv1a32(payload)), saturation


def _network_header(data: bytes) -> tuple[int, int, int, int, int, list[int]]:
    if len(data) < 28 or data[:8] != MAGIC:
        raise NnueError("file is not a TROXNNUE network")
    version, inputs, hidden = struct.unpack_from("<III", data, 8)
    if version not in SUPPORTED_FORMAT_VERSIONS:
        raise NnueError(f"unsupported TROXNNUE format version {version}")
    if inputs != INPUTS:
        raise NnueError(f"network has {inputs} inputs, expected {INPUTS}")
    if not 1 <= hidden <= MAX_HIDDEN:
        raise NnueError(f"hidden size must be between 1 and {MAX_HIDDEN}")
    if version in (4, 5):
        if len(data) < 32:
            raise NnueError("network header is truncated")
        buckets, eval_scale_q8 = struct.unpack_from("<II", data, 20)
        if not 1 <= buckets <= V4_MAX_OUTPUT_BUCKETS:
            raise NnueError(
                f"output buckets must be between 1 and {V4_MAX_OUTPUT_BUCKETS}"
            )
        if eval_scale_q8 <= 0:
            raise NnueError("eval scale must be positive")
        if version == 5:
            if len(data) < V5_HEADER_SIZE:
                raise NnueError("v5 network header is truncated")
            king_buckets = struct.unpack_from("<I", data, 28)[0]
            if not 1 <= king_buckets <= V5_MAX_KING_BUCKETS:
                raise NnueError(
                    f"king buckets must be between 1 and {V5_MAX_KING_BUCKETS}"
                )
            layout = list(data[32:V5_HEADER_SIZE])
            if any(entry >= king_buckets for entry in layout):
                raise NnueError("king bucket layout entry is out of range")
            if set(layout) != set(range(king_buckets)):
                raise NnueError("king bucket layout must use every king bucket")
            expected = (
                V5_HEADER_SIZE
                + 2 * hidden * INPUTS * king_buckets
                + 2 * hidden
                + 4 * buckets * hidden
                + 4 * buckets
                + 4
            )
        else:
            king_buckets = 1
            layout = [0] * V5_KING_BUCKET_LAYOUT_SIZE
            expected = (
                28
                + 2 * hidden * INPUTS
                + 2 * hidden
                + 4 * buckets * hidden
                + 4 * buckets
                + 4
            )
    else:
        buckets = 1
        eval_scale_q8 = V4_EVAL_SCALE_Q8
        king_buckets = 1
        layout = [0] * V5_KING_BUCKET_LAYOUT_SIZE
        expected = 28 + 2 * hidden * (INPUTS + 2)
    if len(data) != expected:
        raise NnueError(f"network size {len(data)} does not match hidden size {hidden}")
    checksum = struct.unpack_from("<I", data, len(data) - 4)[0]
    if checksum != fnv1a32(data[:-4]):
        raise NnueError("network checksum does not match")
    return version, hidden, buckets, eval_scale_q8, king_buckets, layout


def parse_nnue_bytes(data: bytes) -> dict[str, np.ndarray]:
    version, hidden, buckets, eval_scale_q8, king_buckets, layout = _network_header(
        data
    )
    if version in (4, 5):
        offset = V5_HEADER_SIZE if version == 5 else 28
        feature_buckets = king_buckets if version == 5 else 1
        w1 = (
            np.frombuffer(
                data,
                dtype="<i2",
                count=INPUTS * feature_buckets * hidden,
                offset=offset,
            )
            .reshape((INPUTS * feature_buckets, hidden))
            .astype(np.float32)
            / float(V4_ACTIVATION_LIMIT)
        )
        offset += INPUTS * feature_buckets * hidden * 2
        b1 = (
            np.frombuffer(data, dtype="<i2", count=hidden, offset=offset)
            .astype(np.float32)
            / float(V4_ACTIVATION_LIMIT)
        )
        offset += hidden * 2
        w2 = (
            np.frombuffer(
                data, dtype="<i2", count=buckets * 2 * hidden, offset=offset
            )
            .reshape((buckets, 2 * hidden))
            .astype(np.float32)
            / float(V4_OUTPUT_WEIGHT_SCALE)
        )
        offset += buckets * 2 * hidden * 2
        b2 = (
            np.frombuffer(data, dtype="<i4", count=buckets, offset=offset)
            .astype(np.float32)
            / float(V4_ACTIVATION_LIMIT * V4_OUTPUT_WEIGHT_SCALE)
        )
        arrays: dict[str, Any] = {
            "feature_weights": w1,
            "feature_bias": b1,
            "output_weights": w2,
            "output_biases": b2,
            "format_version": np.array(version, dtype=np.int32),
            "output_buckets": np.array(buckets, dtype=np.int32),
            "eval_scale_q8": np.array(eval_scale_q8, dtype=np.int32),
        }
        if version == 5:
            arrays["king_buckets"] = np.array(king_buckets, dtype=np.int32)
            arrays["king_bucket_layout"] = np.array(layout, dtype=np.int32)
        return validate_weights(arrays)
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
            "format_version": np.array(version, dtype=np.int32),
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
    format_version: int = FORMAT_VERSION,
    output_buckets: int | None = None,
    eval_scale_q8: int | None = None,
    king_buckets: int | None = None,
    king_bucket_layout: list[int] | None = None,
    parent_sha256: str = "",
    lineage: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    base = public_url.rstrip("/")
    manifest: dict[str, Any] = {
        "format": "TROXNNUE",
        "format_version": int(format_version),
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
    if output_buckets is not None:
        manifest["output_buckets"] = int(output_buckets)
    if eval_scale_q8 is not None:
        manifest["eval_scale_q8"] = int(eval_scale_q8)
    if king_buckets is not None:
        manifest["king_buckets"] = int(king_buckets)
    if king_bucket_layout is not None:
        manifest["king_bucket_layout"] = [int(entry) for entry in king_bucket_layout]
    if validation_loss is not None:
        manifest["validation_loss"] = validation_loss
    if quantized_loss is not None:
        manifest["quantized_loss"] = quantized_loss
    if source_submission is not None:
        manifest["source_submission"] = int(source_submission)
    if promoted_by is not None:
        manifest["promoted_by"] = promoted_by
    if parent_sha256:
        manifest["parent_sha256"] = parent_sha256
    if lineage:
        manifest["lineage"] = lineage
    return manifest
