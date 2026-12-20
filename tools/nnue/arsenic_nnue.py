#!/usr/bin/env python3
"""Generate self-play games, train, and submit quantized NNUE networks.

The ``selfplay`` command runs Arsenic against itself and writes one FEN per
line with a result token. The ``train`` command trains a network on those
positions using the GPU and CPU at the same time when CUDA is available.
The ``submit`` command uploads a finished network to Trioxide Test.

Input to ``train`` is one position per line: a FEN, a separator (``|`` or a
tab, or just whitespace), and the game result from White's point of view
(``1-0``, ``0-1``, ``1/2-1/2``, or a number in [0, 1]). Positions are encoded
from the side-to-move perspective, matching ``trioxide::nnue`` in
libtrioxide.

When CUDA is available and ``--cpu-fraction`` is 0, the GPU trains weights
while a CPU thread prepares the next sparse feature batch, so batch prep
overlaps with GPU compute. With ``--cpu-fraction`` between 0 and 1, each batch
is split between a GPU model copy and a CPU model copy with identical weights.
Both shards run forward and backward concurrently, their gradients sum to the
full-batch gradient, and the CPU master takes one optimizer step. The exported
file uses the TROXNNUE v2 layout and is loaded by Arsenic through ``EvalFile``.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import copy
import hashlib
import json
import math
import os
import queue
import re
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

INPUTS = 768
MAX_HIDDEN = 512
MAX_PIECES = 32
WEIGHT_SCALE = 1024
ACTIVATION_SHIFT = 5
ACTIVATION_LIMIT = 127
ACTIVATION_SCALE = WEIGHT_SCALE >> ACTIVATION_SHIFT
OUTPUT_WEIGHT_SHIFT = 10
OUTPUT_SHIFT = ACTIVATION_SHIFT + OUTPUT_WEIGHT_SHIFT
MAX_ACTIVATION = ACTIVATION_LIMIT / ACTIVATION_SCALE
MAX_WEIGHT = 32767
MIN_WEIGHT = -32768
MAX_OUTPUT_BIAS = 2**31 - 1
MIN_OUTPUT_BIAS = -(2**31)
MAGIC = b"TROXNNUE"
FORMAT_VERSION = 2
SUPPORTED_FORMAT_VERSIONS = (1, 2)
WDL_SCALE = 0.00368208

PIECE_INDEX = {piece: index for index, piece in enumerate("PNBRQK")}
PIECE_INDEX.update(
    {piece.lower(): index + 6 for index, piece in enumerate("PNBRQK")}
)
RESULT_TOKENS = {
    "1-0": 1.0,
    "0-1": 0.0,
    "1/2-1/2": 0.5,
    "draw": 0.5,
}


class NnueNet(nn.Module):
    # Feature inputs are sparse bags of active piece-square indices, matching
    # the accumulator in libtrioxide without building a dense 768-wide row.
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.features = nn.EmbeddingBag(INPUTS, hidden, mode="sum")
        nn.init.normal_(self.features.weight, std=1.0 / math.sqrt(INPUTS))
        self.feature_bias = nn.Parameter(torch.zeros(hidden))
        self.output = nn.Linear(hidden, 1)

    def forward(
        self, indices: torch.Tensor, offsets: torch.Tensor
    ) -> torch.Tensor:
        accumulator = self.features(indices, offsets) + self.feature_bias
        hidden = torch.clamp(accumulator, 0.0, MAX_ACTIVATION)
        return self.output(hidden).squeeze(-1)


def parse_result(token: str) -> float:
    key = token.strip().lower()
    if key in RESULT_TOKENS:
        return RESULT_TOKENS[key]
    try:
        value = float(key)
    except ValueError as exc:
        raise ValueError(f"invalid result '{token}'") from exc
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"result out of range '{token}'")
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
        raise ValueError("expected a FEN followed by a result")
    return " ".join(fields[:-1]), fields[-1]


def parse_fen(fen: str, color_relative: bool = False) -> tuple[list[int], bool]:
    fields = fen.split()
    if len(fields) < 2 or fields[1] not in ("w", "b"):
        raise ValueError("FEN needs a board and side to move")
    ranks = fields[0].split("/")
    if len(ranks) != 8:
        raise ValueError("FEN board needs eight ranks")
    black_to_move = fields[1] == "b"
    features: list[int] = []
    for row, rank_text in enumerate(ranks):
        file_index = 0
        rank = 7 - row
        for character in rank_text:
            if character.isdigit():
                file_index += int(character)
                continue
            piece_index = PIECE_INDEX.get(character)
            if piece_index is None or file_index >= 8:
                raise ValueError(f"invalid board character '{character}'")
            if color_relative and black_to_move:
                piece_index = (piece_index + 6) % 12
            square = rank * 8 + file_index
            relative = square ^ 56 if black_to_move else square
            features.append(piece_index * 64 + relative)
            file_index += 1
        if file_index != 8:
            raise ValueError("FEN rank does not cover eight files")
    if not features:
        raise ValueError("FEN board has no pieces")
    return features, black_to_move


def load_dataset(
    path: Path, max_positions: int | None, color_relative: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    capacity = 1024
    features = np.empty((capacity, MAX_PIECES), dtype=np.uint16)
    targets = np.empty(capacity, dtype=np.float32)
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                fen, result_token = split_line(line)
                pieces, black_to_move = parse_fen(fen, color_relative)
                result = parse_result(result_token)
            except ValueError as error:
                raise SystemExit(f"{path}:{line_number}: {error}") from error
            if len(pieces) > MAX_PIECES:
                raise SystemExit(
                    f"{path}:{line_number}: more than {MAX_PIECES} pieces"
                )
            if count == capacity:
                capacity *= 2
                grown_features = np.empty((capacity, MAX_PIECES), dtype=np.uint16)
                grown_targets = np.empty(capacity, dtype=np.float32)
                grown_features[:count] = features[:count]
                grown_targets[:count] = targets[:count]
                features = grown_features
                targets = grown_targets
            row = features[count]
            row.fill(0)
            for slot, feature in enumerate(pieces):
                row[slot] = feature + 1
            targets[count] = 1.0 - result if black_to_move else result
            count += 1
            if max_positions is not None and count >= max_positions:
                break
    return features[:count], targets[:count]


def make_batch(
    features: np.ndarray,
    targets: np.ndarray,
    ids: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = features[ids]
    mask = rows > 0
    counts = mask.sum(axis=1, dtype=np.int64)
    flat = rows[mask].astype(np.int64) - 1
    offsets = np.zeros(len(ids), dtype=np.int64)
    if len(ids) > 1:
        np.cumsum(counts[:-1], out=offsets[1:])
    indices = torch.from_numpy(flat).to(
        device, non_blocking=device.type == "cuda"
    )
    offset_tensor = torch.from_numpy(offsets).to(
        device, non_blocking=device.type == "cuda"
    )
    y = torch.from_numpy(targets[ids]).to(
        device, non_blocking=device.type == "cuda"
    )
    return indices, offset_tensor, y


def loss_fn(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    expected = torch.sigmoid(prediction * WDL_SCALE)
    return torch.mean((expected - target) ** 2)


def evaluate(
    model: nn.Module,
    features: np.ndarray,
    targets: np.ndarray,
    ids: np.ndarray,
    device: torch.device,
    chunk: int = 1024,
) -> tuple[float, np.ndarray]:
    if len(ids) == 0:
        return 0.0, np.empty(0, dtype=np.float32)
    model.eval()
    total_loss = 0.0
    total = 0
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(ids), chunk):
            batch = ids[start : start + chunk]
            indices, offsets, y = make_batch(features, targets, batch, device)
            prediction = model(indices, offsets)
            loss = loss_fn(prediction, y)
            total_loss += float(loss.item()) * len(batch)
            total += len(batch)
            predictions.append(prediction.detach().cpu().numpy())
    model.train()
    return total_loss / total, np.concatenate(predictions)


def quantize(
    model: NnueNet,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, dict[str, int]]:
    w1 = model.features.weight.detach().cpu().numpy()
    b1 = model.feature_bias.detach().cpu().numpy()
    w2 = model.output.weight.detach().cpu().numpy().reshape(-1)
    b2 = float(model.output.bias.detach().cpu().item())

    def quantize_array(values: np.ndarray) -> tuple[np.ndarray, int]:
        scaled = np.rint(values.astype(np.float64) * WEIGHT_SCALE)
        clipped = np.clip(scaled, MIN_WEIGHT, MAX_WEIGHT)
        saturated = int(np.count_nonzero(scaled != clipped))
        return clipped.astype(np.int16), saturated

    w1_q, sat_w1 = quantize_array(w1)
    b1_q, sat_b1 = quantize_array(b1)
    w2_q, sat_w2 = quantize_array(w2)
    b2_scaled = float(np.rint(b2 * ACTIVATION_SCALE * WEIGHT_SCALE))
    b2_q = int(np.clip(b2_scaled, MIN_OUTPUT_BIAS, MAX_OUTPUT_BIAS))
    sat_b2 = int(b2_scaled != b2_q)
    saturation = {
        "feature_weights": sat_w1,
        "feature_bias": sat_b1,
        "output_weights": sat_w2,
        "output_bias": sat_b2,
    }
    return w1_q, b1_q, w2_q, b2_q, saturation


def fnv1a32(data: bytes) -> int:
    digest = 2166136261
    for byte in data:
        digest = ((digest ^ byte) * 16777619) & 0xFFFFFFFF
    return digest


def serialize(
    w1_q: np.ndarray,
    b1_q: np.ndarray,
    w2_q: np.ndarray,
    b2_q: int,
    version: int = FORMAT_VERSION,
) -> bytes:
    hidden = int(w1_q.shape[1])
    header = MAGIC + struct.pack("<III", version, INPUTS, hidden)
    payload = (
        header
        + w1_q.astype("<i2").tobytes(order="C")
        + b1_q.astype("<i2").tobytes(order="C")
        + w2_q.astype("<i2").tobytes(order="C")
        + struct.pack("<i", b2_q)
    )
    return payload + struct.pack("<I", fnv1a32(payload))


def quantized_scores(
    w1_q: np.ndarray,
    b1_q: np.ndarray,
    w2_q: np.ndarray,
    b2_q: int,
    features: np.ndarray,
    ids: np.ndarray,
    chunk: int = 256,
) -> np.ndarray:
    w1 = w1_q.astype(np.int64)
    b1 = b1_q.astype(np.int64)
    w2 = w2_q.astype(np.int64)
    scores: list[np.ndarray] = []
    for start in range(0, len(ids), chunk):
        batch = ids[start : start + chunk]
        rows = features[batch].astype(np.int64)
        dense = np.zeros((len(batch), INPUTS + 1), dtype=np.int64)
        np.put_along_axis(dense, rows, (rows > 0).astype(np.int64), axis=1)
        x = dense[:, 1:]
        accumulator = x @ w1 + b1
        activation = np.clip(
            accumulator >> ACTIVATION_SHIFT, 0, ACTIVATION_LIMIT
        )
        total = (activation @ w2 + b2_q) >> OUTPUT_SHIFT
        scores.append(total.astype(np.float64))
    if not scores:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(scores)


def split_batch(
    batch: np.ndarray, cpu_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    count = len(batch)
    if count < 2:
        return batch, np.empty(0, dtype=batch.dtype)
    cpu_count = int(round(count * cpu_fraction))
    cpu_count = max(1, min(count - 1, cpu_count))
    return batch[:cpu_count], batch[cpu_count:]


def train_single(
    model: nn.Module,
    device: torch.device,
    args: argparse.Namespace,
    features: np.ndarray,
    targets: np.ndarray,
    train_ids: np.ndarray,
    validation_ids: np.ndarray,
    rng: np.random.Generator,
) -> float:
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    training_seconds = 0.0

    def prepare(batch_ids: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return make_batch(features, targets, batch_ids, torch.device("cpu"))

    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(train_ids)
        batches = [
            order[start : start + args.batch_size]
            for start in range(0, len(order), args.batch_size)
        ]
        epoch_start = time.perf_counter()
        loss_sum = 0.0
        seen = 0
        if device.type == "cuda" and batches:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(prepare, batches[0])
                for index, batch in enumerate(batches):
                    cpu_indices, cpu_offsets, cpu_y = future.result()
                    if index + 1 < len(batches):
                        future = executor.submit(prepare, batches[index + 1])
                    indices = cpu_indices.to(device, non_blocking=True)
                    offsets = cpu_offsets.to(device, non_blocking=True)
                    y = cpu_y.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model(indices, offsets)
                    loss = loss_fn(prediction, y)
                    loss.backward()
                    optimizer.step()
                    loss_sum += float(loss.item()) * len(batch)
                    seen += len(batch)
        else:
            for batch in batches:
                indices, offsets, y = make_batch(
                    features, targets, batch, device
                )
                optimizer.zero_grad(set_to_none=True)
                prediction = model(indices, offsets)
                loss = loss_fn(prediction, y)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.item()) * len(batch)
                seen += len(batch)
        seconds = time.perf_counter() - epoch_start
        training_seconds += seconds
        validation_loss, _ = evaluate(
            model, features, targets, validation_ids, device
        )
        print(
            f"epoch {epoch}/{args.epochs} "
            f"train_loss={loss_sum / max(seen, 1):.6f} "
            f"val_loss={validation_loss:.6f} "
            f"positions_per_s={seen / max(seconds, 1e-9):.0f}",
            flush=True,
        )
    return training_seconds


def train_hybrid(
    master: NnueNet,
    gpu_model: NnueNet,
    args: argparse.Namespace,
    features: np.ndarray,
    targets: np.ndarray,
    train_ids: np.ndarray,
    validation_ids: np.ndarray,
    rng: np.random.Generator,
) -> float:
    gpu_device = torch.device("cuda")
    optimizer = torch.optim.AdamW(
        master.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    training_seconds = 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        for epoch in range(1, args.epochs + 1):
            master.train()
            gpu_model.train()
            order = rng.permutation(train_ids)
            epoch_start = time.perf_counter()
            loss_sum = 0.0
            seen = 0
            for start in range(0, len(order), args.batch_size):
                batch = order[start : start + args.batch_size]
                if len(batch) < 2:
                    continue
                total = len(batch)
                cpu_ids, gpu_ids = split_batch(batch, args.cpu_fraction)
                gpu_model.load_state_dict(master.state_dict())
                optimizer.zero_grad(set_to_none=True)
                gpu_model.zero_grad(set_to_none=True)

                def run_cpu_shard() -> float:
                    indices_cpu, offsets_cpu, y_cpu = make_batch(
                        features, targets, cpu_ids, torch.device("cpu")
                    )
                    prediction = master(indices_cpu, offsets_cpu)
                    loss = loss_fn(prediction, y_cpu) * (len(cpu_ids) / total)
                    loss.backward()
                    return float(loss.item())

                future = executor.submit(run_cpu_shard)
                indices_gpu, offsets_gpu, y_gpu = make_batch(
                    features, targets, gpu_ids, gpu_device
                )
                prediction_gpu = gpu_model(indices_gpu, offsets_gpu)
                loss_gpu = (
                    loss_fn(prediction_gpu, y_gpu) * (len(gpu_ids) / total)
                )
                loss_gpu.backward()
                gpu_loss_value = float(loss_gpu.item())
                cpu_loss_value = future.result()

                for master_parameter, gpu_parameter in zip(
                    master.parameters(), gpu_model.parameters()
                ):
                    gpu_grad = gpu_parameter.grad
                    if gpu_grad is None:
                        continue
                    gpu_grad_cpu = gpu_grad.detach().to("cpu", copy=True)
                    if master_parameter.grad is None:
                        master_parameter.grad = gpu_grad_cpu
                    else:
                        master_parameter.grad.add_(gpu_grad_cpu)
                optimizer.step()
                loss_sum += (cpu_loss_value + gpu_loss_value) * total
                seen += total
            seconds = time.perf_counter() - epoch_start
            training_seconds += seconds
            validation_loss, _ = evaluate(
                master, features, targets, validation_ids, torch.device("cpu")
            )
            print(
                f"epoch {epoch}/{args.epochs} "
                f"train_loss={loss_sum / max(seen, 1):.6f} "
                f"val_loss={validation_loss:.6f} "
                f"positions_per_s={seen / max(seconds, 1e-9):.0f}",
                flush=True,
            )
    return training_seconds


WEIGHT_KEYS = (
    "feature_weights",
    "feature_bias",
    "output_weights",
    "output_bias",
)


def load_weights_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    return normalize_weights(arrays)


def normalize_weights(arrays: dict) -> dict[str, np.ndarray]:
    for key in WEIGHT_KEYS:
        if key not in arrays:
            raise ValueError(f"weights are missing {key}")
    feature_weights = np.asarray(arrays["feature_weights"], dtype=np.float32)
    if feature_weights.ndim != 2 or feature_weights.shape[0] != INPUTS:
        raise ValueError("feature_weights must have shape [768, hidden]")
    hidden = int(feature_weights.shape[1])
    if not 1 <= hidden <= MAX_HIDDEN:
        raise ValueError(f"hidden must be between 1 and {MAX_HIDDEN}")
    feature_bias = np.asarray(arrays["feature_bias"], dtype=np.float32).reshape(-1)
    output_weights = np.asarray(arrays["output_weights"], dtype=np.float32).reshape(-1)
    output_bias = np.asarray(arrays["output_bias"], dtype=np.float32).reshape(-1)
    if feature_bias.shape != (hidden,) or output_weights.shape != (hidden,):
        raise ValueError("bias or output weight shape does not match hidden")
    if output_bias.shape != (1,):
        raise ValueError("output_bias must have shape [1]")
    return {
        "feature_weights": feature_weights,
        "feature_bias": feature_bias,
        "output_weights": output_weights,
        "output_bias": output_bias,
    }


def model_from_weights(weights: dict[str, np.ndarray]) -> NnueNet:
    normalized = normalize_weights(weights)
    hidden = int(normalized["feature_weights"].shape[1])
    model = NnueNet(hidden)
    model.load_state_dict(
        {
            "features.weight": torch.from_numpy(normalized["feature_weights"].copy()),
            "feature_bias": torch.from_numpy(normalized["feature_bias"].copy()),
            "output.weight": torch.from_numpy(
                normalized["output_weights"].reshape(1, hidden).copy()
            ),
            "output.bias": torch.from_numpy(normalized["output_bias"].copy()),
        }
    )
    return model


def weights_from_model(model: NnueNet) -> dict[str, np.ndarray]:
    return {
        "feature_weights": model.features.weight.detach().cpu().numpy().astype(np.float32),
        "feature_bias": model.feature_bias.detach().cpu().numpy().astype(np.float32),
        "output_weights": model.output.weight.detach().cpu().numpy().reshape(-1).astype(np.float32),
        "output_bias": model.output.bias.detach().cpu().numpy().astype(np.float32),
    }


def train_distributed(
    model: NnueNet,
    features: np.ndarray,
    targets: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device: str = "auto",
    cpu_fraction: float = 0.0,
    threads: int = 0,
    cancel_event: object | None = None,
) -> dict:
    """Train a model on a local shard and return metrics.

    Uses the GPU with a CPU prefetch thread when CUDA is available and
    cpu_fraction is zero. With a positive cpu_fraction, GPU and CPU model
    copies train separate batch shards concurrently and sum gradients on the
    CPU master. CPU-only machines train on the CPU.
    """
    if not 0.0 <= cpu_fraction < 1.0:
        raise ValueError("cpu_fraction must be in [0, 1)")
    if threads > 0:
        torch.set_num_threads(threads)
    else:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    if device == "cpu":
        use_cuda = False
    elif device == "cuda":
        use_cuda = torch.cuda.is_available()
        if not use_cuda:
            raise ValueError("CUDA was requested but is not available")
    elif device == "auto":
        use_cuda = torch.cuda.is_available()
    else:
        raise ValueError("device must be auto, cuda, or cpu")
    torch.manual_seed(int(seed) & 0xFFFFFFFF)
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    position_ids = np.arange(len(targets), dtype=np.int64)

    def cancelled() -> bool:
        return cancel_event is not None and bool(cancel_event.is_set())  # type: ignore[attr-defined]

    started = time.perf_counter()
    seen = 0
    loss_sum = 0.0
    if use_cuda and 0.0 < cpu_fraction < 1.0:
        gpu_device = torch.device("cuda")
        master = model
        gpu_model = copy.deepcopy(master).to(gpu_device)
        optimizer = torch.optim.AdamW(
            master.parameters(), lr=lr, weight_decay=weight_decay
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            for _epoch in range(epochs):
                master.train()
                gpu_model.train()
                order = rng.permutation(position_ids)
                for start in range(0, len(order), batch_size):
                    if cancelled():
                        raise InterruptedError("training cancelled")
                    batch = order[start : start + batch_size]
                    if len(batch) < 2:
                        continue
                    total = len(batch)
                    cpu_ids, gpu_ids = split_batch(batch, cpu_fraction)
                    gpu_model.load_state_dict(master.state_dict())
                    optimizer.zero_grad(set_to_none=True)
                    gpu_model.zero_grad(set_to_none=True)

                    def run_cpu_shard() -> float:
                        indices_cpu, offsets_cpu, y_cpu = make_batch(
                            features, targets, cpu_ids, torch.device("cpu")
                        )
                        prediction = master(indices_cpu, offsets_cpu)
                        loss = loss_fn(prediction, y_cpu) * (len(cpu_ids) / total)
                        loss.backward()
                        return float(loss.item())

                    future = executor.submit(run_cpu_shard)
                    indices_gpu, offsets_gpu, y_gpu = make_batch(
                        features, targets, gpu_ids, gpu_device
                    )
                    prediction_gpu = gpu_model(indices_gpu, offsets_gpu)
                    loss_gpu = loss_fn(prediction_gpu, y_gpu) * (len(gpu_ids) / total)
                    loss_gpu.backward()
                    gpu_loss_value = float(loss_gpu.item())
                    cpu_loss_value = future.result()
                    for master_parameter, gpu_parameter in zip(
                        master.parameters(), gpu_model.parameters()
                    ):
                        gpu_grad = gpu_parameter.grad
                        if gpu_grad is None:
                            continue
                        gpu_grad_cpu = gpu_grad.detach().to("cpu", copy=True)
                        if master_parameter.grad is None:
                            master_parameter.grad = gpu_grad_cpu
                        else:
                            master_parameter.grad.add_(gpu_grad_cpu)
                    optimizer.step()
                    loss_sum += (cpu_loss_value + gpu_loss_value) * total
                    seen += total
        train_device = "cuda+cpu"
        gpu_name = torch.cuda.get_device_name(0)
    else:
        train_device_obj = torch.device("cuda") if use_cuda else torch.device("cpu")
        model.to(train_device_obj)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        for _epoch in range(epochs):
            order = rng.permutation(position_ids)
            batches = [
                order[start : start + batch_size]
                for start in range(0, len(order), batch_size)
            ]
            if use_cuda and batches:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    def prepare(batch_ids: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                        return make_batch(
                            features, targets, batch_ids, torch.device("cpu")
                        )

                    future = executor.submit(prepare, batches[0])
                    for index, batch in enumerate(batches):
                        if cancelled():
                            raise InterruptedError("training cancelled")
                        cpu_indices, cpu_offsets, cpu_y = future.result()
                        if index + 1 < len(batches):
                            future = executor.submit(prepare, batches[index + 1])
                        indices = cpu_indices.to(train_device_obj, non_blocking=True)
                        offsets = cpu_offsets.to(train_device_obj, non_blocking=True)
                        y = cpu_y.to(train_device_obj, non_blocking=True)
                        optimizer.zero_grad(set_to_none=True)
                        prediction = model(indices, offsets)
                        loss = loss_fn(prediction, y)
                        loss.backward()
                        optimizer.step()
                        loss_sum += float(loss.item()) * len(batch)
                        seen += len(batch)
            else:
                for batch in batches:
                    if cancelled():
                        raise InterruptedError("training cancelled")
                    indices, offsets, y = make_batch(
                        features, targets, batch, train_device_obj
                    )
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model(indices, offsets)
                    loss = loss_fn(prediction, y)
                    loss.backward()
                    optimizer.step()
                    loss_sum += float(loss.item()) * len(batch)
                    seen += len(batch)
        train_device = "cuda" if use_cuda else "cpu"
        gpu_name = torch.cuda.get_device_name(0) if use_cuda else ""
    model.to(torch.device("cpu"))
    seconds = max(time.perf_counter() - started, 1e-9)
    return {
        "train_loss": loss_sum / max(seen, 1),
        "positions": seen,
        "seconds": seconds,
        "device": train_device,
        "gpu_name": gpu_name,
        "positions_per_s": seen / seconds,
    }


def nnue_format_version(data: bytes) -> int:
    if len(data) < 28 or data[:8] != b"TROXNNUE":
        raise ValueError("not a TROXNNUE network")
    version, inputs, hidden = struct.unpack_from("<III", data, 8)
    if version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(f"unsupported TROXNNUE version {version}")
    if inputs != INPUTS:
        raise ValueError(f"network has {inputs} inputs, expected {INPUTS}")
    if not 1 <= hidden <= MAX_HIDDEN:
        raise ValueError(f"hidden must be between 1 and {MAX_HIDDEN}")
    expected = 28 + 2 * hidden * (INPUTS + 2)
    if len(data) != expected:
        raise ValueError(f"network size {len(data)} does not match hidden {hidden}")
    checksum = struct.unpack_from("<I", data, len(data) - 4)[0]
    if checksum != fnv1a32(data[:-4]):
        raise ValueError("network checksum does not match")
    return int(version)


def parse_nnue_weights(data: bytes) -> dict[str, np.ndarray]:
    """Parse a TROXNNUE v1 or v2 file into float weights for warm starts."""
    nnue_format_version(data)
    hidden = struct.unpack_from("<I", data, 16)[0]
    offset = 20
    feature_weights = (
        np.frombuffer(data, dtype="<i2", count=INPUTS * hidden, offset=offset)
        .reshape((INPUTS, hidden))
        .astype(np.float32)
        / float(WEIGHT_SCALE)
    )
    offset += INPUTS * hidden * 2
    feature_bias = (
        np.frombuffer(data, dtype="<i2", count=hidden, offset=offset)
        .astype(np.float32)
        / float(WEIGHT_SCALE)
    )
    offset += hidden * 2
    output_weights = (
        np.frombuffer(data, dtype="<i2", count=hidden, offset=offset)
        .astype(np.float32)
        / float(WEIGHT_SCALE)
    )
    offset += hidden * 2
    output_bias = np.array(
        [
            int(np.frombuffer(data, dtype="<i4", count=1, offset=offset)[0])
            / float(ACTIVATION_SCALE * WEIGHT_SCALE)
        ],
        dtype=np.float32,
    )
    return normalize_weights(
        {
            "feature_weights": feature_weights,
            "feature_bias": feature_bias,
            "output_weights": output_weights,
            "output_bias": output_bias,
        }
    )


def manifest_path_for(net_path: Path) -> Path:
    return net_path.parent / f"{net_path.name}.json"


def is_in_check(fen: str) -> bool:
    """Return whether the side to move is in check in a FEN."""
    fields = fen.split()
    if len(fields) < 2 or fields[1] not in ("w", "b"):
        return False
    board: dict[tuple[int, int], str] = {}
    ranks = fields[0].split("/")
    if len(ranks) != 8:
        return False
    for rank_index, row in enumerate(ranks):
        rank = 8 - rank_index
        file = 0
        for ch in row:
            if ch.isdigit():
                file += int(ch)
            else:
                if file < 8:
                    board[(file, rank)] = ch
                file += 1
    side = fields[1]
    king = "K" if side == "w" else "k"
    king_square = next((sq for sq, piece in board.items() if piece == king), None)
    if king_square is None:
        return False
    kf, kr = king_square
    enemy_pawn = "p" if side == "w" else "P"
    enemy_knight = "n" if side == "w" else "N"
    enemy_bishop = "b" if side == "w" else "B"
    enemy_rook = "r" if side == "w" else "R"
    enemy_queen = "q" if side == "w" else "Q"
    enemy_king = "k" if side == "w" else "K"
    pawn_rank = kr + 1 if side == "w" else kr - 1
    for df in (-1, 1):
        if board.get((kf + df, pawn_rank)) == enemy_pawn:
            return True
    for df, dr in ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)):
        if board.get((kf + df, kr + dr)) == enemy_knight:
            return True
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if (df or dr) and board.get((kf + df, kr + dr)) == enemy_king:
                return True
    for df, dr, pieces in (
        (1, 0, (enemy_rook, enemy_queen)),
        (-1, 0, (enemy_rook, enemy_queen)),
        (0, 1, (enemy_rook, enemy_queen)),
        (0, -1, (enemy_rook, enemy_queen)),
        (1, 1, (enemy_bishop, enemy_queen)),
        (1, -1, (enemy_bishop, enemy_queen)),
        (-1, 1, (enemy_bishop, enemy_queen)),
        (-1, -1, (enemy_bishop, enemy_queen)),
    ):
        f, r = kf + df, kr + dr
        while 0 <= f < 8 and 1 <= r <= 8:
            piece = board.get((f, r))
            if piece is not None:
                if piece in pieces:
                    return True
                break
            f += df
            r += dr
    return False


class SelfPlayError(RuntimeError):
    pass


class SelfPlayEngine:
    def __init__(self, path: str, options: list[tuple[str, str]], timeout: float) -> None:
        engine_path = Path(path)
        if not engine_path.is_file():
            raise SelfPlayError(
                f"engine binary not found: {path}; build it with ./build.sh or pass --engine"
            )
        try:
            self.process = subprocess.Popen(
                [str(engine_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError as error:
            raise SelfPlayError(f"cannot start engine {path}: {error}") from error
        self.timeout = timeout
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.reader.start()
        self.send("uci")
        self._read_until(lambda line: line == "uciok")
        for name, value in options:
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self._read_until(lambda line: line == "readyok")

    def _read_loop(self) -> None:
        assert self.process.stdout is not None
        try:
            for line in self.process.stdout:
                self.lines.put(line.rstrip("\r\n"))
        finally:
            self.lines.put(None)

    def send(self, command: str) -> None:
        if self.process.stdin is None:
            raise SelfPlayError("engine stdin is closed")
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def _read_until(self, predicate, timeout: float | None = None) -> list[str]:
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        collected: list[str] = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SelfPlayError("engine timed out")
            try:
                line = self.lines.get(timeout=remaining)
            except queue.Empty as error:
                raise SelfPlayError("engine timed out") from error
            if line is None:
                raise SelfPlayError("engine exited unexpectedly")
            collected.append(line)
            if predicate(line):
                return collected

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                self.send("quit")
                self.process.wait(timeout=3)
        except Exception:
            pass
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=3)

    def position(self, moves: list[str], start_fen: str | None) -> None:
        if start_fen:
            command = f"position fen {start_fen}"
        else:
            command = "position startpos"
        if moves:
            command += " moves " + " ".join(moves)
        self.send(command)

    def fen(self) -> str:
        self.send("d")
        lines = self._read_until(lambda line: line.startswith("info string fen "))
        line = next(line for line in lines if line.startswith("info string fen "))
        return line[len("info string fen ") :].strip()

    def legal_moves(self) -> list[str]:
        self.send("go perft 1")
        lines = self._read_until(lambda line: line.startswith("nodes "))
        moves: list[str] = []
        pattern = re.compile(r"^([a-h][1-8][a-h][1-8][qrbn]?):\s+\d+$")
        for line in lines:
            match = pattern.match(line)
            if match:
                moves.append(match.group(1))
        return moves

    def search(self, depth: int) -> tuple[str, int | None]:
        self.send(f"go depth {depth}")
        lines = self._read_until(lambda line: line.startswith("bestmove "))
        best = ""
        score: int | None = None
        for line in lines:
            if line.startswith("bestmove "):
                parts = line.split()
                if len(parts) >= 2:
                    best = parts[1]
            elif line.startswith("info ") and " score " in line:
                fields = line.split()
                for index, token in enumerate(fields):
                    if token == "score" and index + 2 < len(fields):
                        kind = fields[index + 1]
                        try:
                            value = int(fields[index + 2])
                        except ValueError:
                            continue
                        if kind == "cp":
                            score = value
                        elif kind == "mate":
                            score = 100000 if value > 0 else -100000
        if not best:
            raise SelfPlayError("engine returned no bestmove")
        return best, score


def build_selfplay_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arsenic_nnue.py selfplay",
        description="Generate FEN and result training lines from engine self-play.",
    )
    parser.add_argument("--engine", default="build/arsenic/arsenic")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--skip-plies", type=int, default=8)
    parser.add_argument("--random-plies", type=int, default=8)
    parser.add_argument("--positions-per-game", type=int, default=32)
    parser.add_argument("--resign-score", type=int, default=0,
                        help="adjudicate a loss after this many plies losing by cp; 0 disables")
    parser.add_argument("--resign-plies", type=int, default=3)
    parser.add_argument("--start-fen", default=None)
    parser.add_argument(
        "--openings",
        type=Path,
        default=None,
        help="opening file: named UCI move lines or one FEN per line",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="merge new positions into an existing output file",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--hash", type=int, default=64)
    parser.add_argument("--option", action="append", default=[],
                        metavar="NAME=VALUE", help="extra UCI option")
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--timeout", type=float, default=60.0)
    return parser


def selfplay_command(args: argparse.Namespace) -> int:
    if args.games < 1:
        raise SystemExit("--games must be positive")
    if args.depth < 1:
        raise SystemExit("--depth must be positive")
    if args.max_plies < 1:
        raise SystemExit("--max-plies must be positive")
    if not 0 <= args.skip_plies <= args.max_plies:
        raise SystemExit("--skip-plies must be in [0, max-plies]")
    if args.random_plies < 0:
        raise SystemExit("--random-plies must be non-negative")
    options = [("Hash", str(args.hash)), ("Threads", str(args.threads))]
    for text in args.option:
        if "=" not in text:
            raise SystemExit(f"--option must be NAME=VALUE, got {text!r}")
        name, value = text.split("=", 1)
        options.append((name.strip(), value.strip()))
    rng = __import__("random").Random(args.seed)
    openings: list[tuple[str | None, list[str]]] = []
    if args.openings is not None:
        if not args.openings.is_file():
            raise SystemExit(f"opening file not found: {args.openings}")
        for line_number, raw in enumerate(
            args.openings.read_text(encoding="utf-8").splitlines(), 1
        ):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line:
                line = line.split(":", 1)[1].strip()
            if not line:
                continue
            tokens = line.split()
            if "/" in tokens[0]:
                openings.append((line, []))
            else:
                openings.append((None, tokens))
        if not openings:
            raise SystemExit(f"no openings found in {args.openings}")
    engine = SelfPlayEngine(args.engine, options, args.timeout)
    outcomes: dict[str, dict[str, Any]] = {}
    if args.append and args.out.is_file():
        for line_number, raw in enumerate(
            args.out.read_text(encoding="utf-8").splitlines(), 1
        ):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                fen, result_token = split_line(line)
                value = parse_result(result_token)
            except ValueError as error:
                raise SystemExit(f"{args.out}:{line_number}: {error}") from error
            key = " ".join(fen.split()[:4])
            entry = outcomes.setdefault(key, {"fen": fen, "sum": 0.0, "count": 0})
            entry["sum"] = float(entry["sum"]) + value
            entry["count"] = int(entry["count"]) + 1
    total_games = 0
    total_positions = 0
    try:
        for game_index in range(args.games):
            engine.send("ucinewgame")
            start_fen = args.start_fen
            moves: list[str] = []
            if openings:
                opening_fen, opening_moves = rng.choice(openings)
                if opening_fen is not None:
                    start_fen = opening_fen
                moves = list(opening_moves)
            game_fens: list[str] = []
            result_token = "1/2-1/2"
            losing_streak = 0
            for ply in range(len(moves), args.max_plies):
                engine.position(moves, start_fen)
                fen = engine.fen()
                side = fen.split()[1]
                if len(moves) < args.random_plies:
                    legal = engine.legal_moves()
                    if not legal:
                        if is_in_check(fen):
                            result_token = "0-1" if side == "w" else "1-0"
                        break
                    move = rng.choice(legal)
                    score = None
                else:
                    move, score = engine.search(args.depth)
                    if move in ("0000", "(none)"):
                        if is_in_check(fen):
                            result_token = "0-1" if side == "w" else "1-0"
                        break
                if args.resign_score > 0 and score is not None:
                    if score <= -args.resign_score:
                        losing_streak += 1
                        if losing_streak >= args.resign_plies:
                            result_token = "0-1" if side == "w" else "1-0"
                            break
                    else:
                        losing_streak = 0
                if ply >= args.skip_plies:
                    game_fens.append(fen)
                moves.append(move)
            if args.positions_per_game > 0 and len(game_fens) > args.positions_per_game:
                chosen = sorted(rng.sample(range(len(game_fens)), args.positions_per_game))
                game_fens = [game_fens[index] for index in chosen]
            value = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result_token]
            for fen in game_fens:
                key = " ".join(fen.split()[:4])
                entry = outcomes.setdefault(key, {"fen": fen, "sum": 0.0, "count": 0})
                entry["sum"] = float(entry["sum"]) + value
                entry["count"] = int(entry["count"]) + 1
                total_positions += 1
            total_games += 1
            if args.games >= 10 and ((game_index + 1) % max(1, args.games // 10) == 0 or game_index + 1 == args.games):
                print(
                    f"selfplay {game_index + 1}/{args.games} games, "
                    f"{len(outcomes)} unique positions",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        engine.close()
    lines: list[str] = []
    for entry in sorted(outcomes.values(), key=lambda item: str(item["fen"])):
        mean = float(entry["sum"]) / max(int(entry["count"]), 1)
        if mean <= 0.001:
            token = "0-1"
        elif mean >= 0.999:
            token = "1-0"
        elif abs(mean - 0.5) <= 0.001:
            token = "1/2-1/2"
        else:
            token = f"{mean:.4f}"
        lines.append(f"{entry['fen']} | {token}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    temporary.replace(args.out)
    print(
        f"wrote {args.out} with {len(lines)} unique positions "
        f"from {total_games} self-play games ({total_positions} sampled)"
    )
    return 0


def build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arsenic_nnue.py train", description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--init-net", type=Path, default=None,
                        help="warm-start from an existing TROXNNUE file")
    parser.add_argument(
        "--format-version",
        type=int,
        choices=SUPPORTED_FORMAT_VERSIONS,
        default=None,
        help="TROXNNUE format version (default 2, or the initial network version)",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--max-positions", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="auto uses CUDA when available and otherwise CPU",
    )
    parser.add_argument(
        "--cpu-fraction",
        type=float,
        default=0.0,
        help="fraction of each batch trained on CPU; 0 trains weights on GPU "
        "and uses the CPU for concurrent batch prefetch",
    )
    parser.add_argument(
        "--save-model",
        type=Path,
        default=None,
        help="optional path for the float PyTorch state dict",
    )
    parser.add_argument("--manifest", type=Path, default=None,
                        help="metadata path (default: <out>.json)")
    parser.add_argument("--notes", default="", help="free-form notes stored in the manifest")
    return parser


def build_submit_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arsenic_nnue.py submit")
    parser.add_argument("--net", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--server", default="https://ttest.spectoria.dev")
    parser.add_argument("--key", default=os.environ.get("TTEST_WORKER_KEY", ""))
    parser.add_argument("--notes", default="")
    parser.add_argument(
        "--match-result",
        default="",
        help="test match evidence stored with the submission (for example result vs embedded)",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser


def build_inspect_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arsenic_nnue.py inspect")
    parser.add_argument("--net", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    return parser


def submit_network(args: argparse.Namespace) -> int:
    net_path: Path = args.net
    if not net_path.is_file():
        print(f"network not found: {net_path}", file=sys.stderr)
        return 1
    blob = net_path.read_bytes()
    try:
        weights = parse_nnue_weights(blob)
    except ValueError as error:
        print(f"invalid network: {error}", file=sys.stderr)
        return 1
    if not args.key:
        print(
            "A worker key is required. Create one on your Trioxide Test account page "
            "and pass --key or set TTEST_WORKER_KEY.",
            file=sys.stderr,
        )
        return 1
    manifest_path = args.manifest or manifest_path_for(net_path)
    metadata: dict = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            print(f"cannot read manifest {manifest_path}: {error}", file=sys.stderr)
            return 1
        if isinstance(loaded, dict):
            metadata = loaded
    hidden = int(weights["feature_weights"].shape[1])
    version = nnue_format_version(blob)
    metadata.setdefault("format", "TROXNNUE")
    metadata.setdefault("format_version", version)
    metadata.setdefault("inputs", INPUTS)
    metadata.setdefault("hidden", hidden)
    metadata.setdefault("sha256", hashlib.sha256(blob).hexdigest())
    metadata.setdefault("size", len(blob))
    if args.notes:
        metadata["notes"] = args.notes
    if args.match_result:
        metadata["match_evidence"] = args.match_result
    payload = {
        "filename": net_path.name,
        "nnue_b64": base64.b64encode(blob).decode("ascii"),
        "metadata": metadata,
        "notes": args.notes or str(metadata.get("notes", "")),
    }
    body = json.dumps(payload).encode("utf-8")
    url = args.server.rstrip("/") + "/api/nnue/submit"
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {args.key}",
            "Content-Type": "application/json",
            "User-Agent": "ArsenicNNUETool/1.0",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            raw = response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(detail).get("error", detail)
        except ValueError:
            pass
        print(f"submission failed ({error.code}): {detail}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        print(f"submission failed: {error}", file=sys.stderr)
        return 1
    try:
        result = json.loads(raw)
    except ValueError:
        result = {}
    print(
        f"submitted {net_path.name} (network #{result.get('id', '?')}): "
        f"status={result.get('status', 'unknown')} hidden={hidden} "
        f"sha256={hashlib.sha256(blob).hexdigest()}"
    )
    print(f"track review status at {args.server.rstrip('/')}/account")
    return 0 if 200 <= status < 300 else 1


def inspect_network(args: argparse.Namespace) -> int:
    net_path: Path = args.net
    if not net_path.is_file():
        print(f"network not found: {net_path}", file=sys.stderr)
        return 1
    blob = net_path.read_bytes()
    try:
        weights = parse_nnue_weights(blob)
    except ValueError as error:
        print(f"invalid network: {error}", file=sys.stderr)
        return 1
    manifest_path = args.manifest or manifest_path_for(net_path)
    manifest = None
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            manifest = None
    info = {
        "path": str(net_path),
        "format": "TROXNNUE",
        "format_version": nnue_format_version(blob),
        "inputs": INPUTS,
        "hidden": int(weights["feature_weights"].shape[1]),
        "size": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "manifest": str(manifest_path) if manifest is not None else None,
    }
    if isinstance(manifest, dict):
        for field, value in manifest.items():
            if field not in info:
                info[field] = value
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0


def train_command(args: argparse.Namespace) -> int:
    if not 1 <= args.hidden <= MAX_HIDDEN:
        raise SystemExit(f"--hidden must be between 1 and {MAX_HIDDEN}")
    if args.epochs < 1:
        raise SystemExit("--epochs must be positive")
    if args.batch_size < 2:
        raise SystemExit("--batch-size must be at least 2")
    if not 0.0 <= args.val_fraction < 1.0:
        raise SystemExit("--val-fraction must be in [0, 1)")
    if not 0.0 <= args.cpu_fraction < 1.0:
        raise SystemExit("--cpu-fraction must be in [0, 1)")
    if args.max_positions is not None and args.max_positions < 2:
        raise SystemExit("--max-positions must be at least 2")
    init_weights = None
    init_sha = ""
    init_version = None
    if args.init_net is not None:
        if not args.init_net.is_file():
            raise SystemExit(f"initial network not found: {args.init_net}")
        init_blob = args.init_net.read_bytes()
        try:
            init_weights = parse_nnue_weights(init_blob)
            init_version = nnue_format_version(init_blob)
        except ValueError as error:
            raise SystemExit(f"invalid initial network: {error}") from error
        init_sha = hashlib.sha256(init_blob).hexdigest()
        hidden = int(init_weights["feature_weights"].shape[1])
        if args.hidden != 256 and args.hidden != hidden:
            raise SystemExit(
                f"--hidden {args.hidden} does not match initial network hidden {hidden}"
            )
        args.hidden = hidden
    if args.format_version is None:
        args.format_version = init_version if init_version is not None else FORMAT_VERSION
    if args.format_version not in SUPPORTED_FORMAT_VERSIONS:
        raise SystemExit(f"--format-version must be one of {SUPPORTED_FORMAT_VERSIONS}")
    if init_version is not None and args.format_version != init_version:
        raise SystemExit(
            f"--format-version {args.format_version} does not match initial network "
            f"version {init_version}"
        )
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    else:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.device == "cpu":
        use_cuda = False
    elif args.device == "cuda":
        use_cuda = torch.cuda.is_available()
        if not use_cuda:
            raise SystemExit("CUDA was requested but is not available")
    else:
        use_cuda = torch.cuda.is_available()
        if not use_cuda:
            print(
                "CUDA is not available; training on CPU. "
                "Install a CUDA PyTorch build and verify torch.cuda.is_available() "
                "to use the GPU.",
                file=sys.stderr,
                flush=True,
            )
    if args.cpu_fraction > 0.0 and not use_cuda:
        print(
            "--cpu-fraction only applies to CUDA training; ignoring it on CPU.",
            file=sys.stderr,
            flush=True,
        )
    started = time.perf_counter()
    features, targets = load_dataset(
        args.input, args.max_positions, color_relative=args.format_version >= 2
    )
    loaded = time.perf_counter() - started
    if len(targets) < 2:
        raise SystemExit("need at least two positions to train")
    permutation = rng.permutation(len(targets))
    validation_count = int(len(targets) * args.val_fraction)
    if args.val_fraction > 0.0 and validation_count == 0:
        validation_count = 1
    if validation_count >= len(targets):
        validation_count = len(targets) - 1
    validation_ids = np.sort(permutation[:validation_count])
    train_ids = np.sort(permutation[validation_count:])
    if len(train_ids) < 2:
        raise SystemExit("need at least two training positions")
    print(
        f"loaded {len(targets)} positions in {loaded:.2f}s "
        f"(train {len(train_ids)}, val {len(validation_ids)})",
        flush=True,
    )
    print(
        f"device={torch.device('cuda') if use_cuda else torch.device('cpu')} "
        f"cpu_fraction={args.cpu_fraction if use_cuda else 0.0} "
        f"hidden={args.hidden} torch_threads={torch.get_num_threads()}",
        flush=True,
    )
    if use_cuda and args.cpu_fraction == 0.0:
        print(
            "pipeline: GPU trains weights while a CPU thread prepares the "
            "next feature batch",
            flush=True,
        )
    master = model_from_weights(init_weights) if init_weights is not None else NnueNet(args.hidden)
    hybrid = use_cuda and 0.0 < args.cpu_fraction < 1.0
    if hybrid:
        print(
            "hybrid step: GPU and CPU gradient splits run concurrently, "
            "gradients are summed on the CPU master",
            flush=True,
        )
        gpu_model = copy.deepcopy(master).to("cuda")
        training_seconds = train_hybrid(
            master, gpu_model, args, features, targets, train_ids, validation_ids, rng,
        )
    else:
        device = torch.device("cuda") if use_cuda else torch.device("cpu")
        training_seconds = train_single(
            master, device, args, features, targets, train_ids, validation_ids, rng,
        )
    master.to(torch.device("cpu"))
    val_loss, float_predictions = evaluate(
        master, features, targets, validation_ids, torch.device("cpu"),
    )
    w1_q, b1_q, w2_q, b2_q, saturation = quantize(master)
    blob = serialize(w1_q, b1_q, w2_q, b2_q, version=args.format_version)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)
    quantized_loss = val_loss
    if len(validation_ids) > 0:
        scores = quantized_scores(w1_q, b1_q, w2_q, b2_q, features, validation_ids)
        expected = 1.0 / (1.0 + np.exp(-scores * WDL_SCALE))
        quantized_loss = float(np.mean((expected - targets[validation_ids]) ** 2))
        if np.std(float_predictions) > 0 and np.std(scores) > 0:
            correlation = float(np.corrcoef(float_predictions, scores)[0, 1])
        else:
            correlation = 1.0
    else:
        correlation = 1.0
    parameter_count = sum(parameter.numel() for parameter in master.parameters())
    positions_per_s = len(train_ids) * args.epochs / max(training_seconds, 1e-9)
    print(
        f"validation_loss={val_loss:.6f} "
        f"quantized_loss={quantized_loss:.6f} "
        f"float_quantized_correlation={correlation:.6f}"
    )
    print(
        f"saturated_weights feature={saturation['feature_weights']} "
        f"bias={saturation['feature_bias']} "
        f"output={saturation['output_weights']} "
        f"output_bias={saturation['output_bias']}"
    )
    print(
        f"parameters={parameter_count} bytes={len(blob)} "
        f"train_seconds={training_seconds:.2f} "
        f"positions_per_s={positions_per_s:.0f}"
    )
    print(f"wrote {args.out}")
    manifest_path = args.manifest or manifest_path_for(args.out)
    manifest = {
        "format": "TROXNNUE",
        "format_version": args.format_version,
        "inputs": INPUTS,
        "hidden": args.hidden,
        "parameters": parameter_count,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "size": len(blob),
        "validation_loss": val_loss,
        "quantized_loss": quantized_loss,
        "float_quantized_correlation": correlation,
        "saturation": saturation,
        "positions": len(targets),
        "train_positions": len(train_ids),
        "validation_positions": len(validation_ids),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "device": "cuda" if use_cuda else "cpu",
        "cpu_fraction": args.cpu_fraction if use_cuda else 0.0,
        "threads": torch.get_num_threads(),
        "train_seconds": training_seconds,
        "positions_per_s": positions_per_s,
        "dataset": {"name": args.input.name, "size": args.input.stat().st_size},
        "init_net": (
            {"name": args.init_net.name, "sha256": init_sha}
            if args.init_net is not None else None
        ),
        "tool": "arsenic_nnue.py",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "notes": args.notes,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}")
    if args.save_model is not None:
        args.save_model.parent.mkdir(parents=True, exist_ok=True)
        torch.save(master.state_dict(), args.save_model)
        print(f"wrote {args.save_model}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arsenic_nnue.py",
        description="Offline NNUE trainer for Arsenic networks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selfplay", help="generate self-play training positions")
    sub.add_parser("train", help="train an offline network")
    sub.add_parser("submit", help="submit a trained network to Trioxide Test")
    sub.add_parser("inspect", help="inspect a TROXNNUE network file")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        build_parser().print_help()
        return 0
    if argv[0] not in ("selfplay", "train", "submit", "inspect"):
        argv.insert(0, "train")
    command, rest = argv[0], argv[1:]
    if command == "selfplay":
        return selfplay_command(build_selfplay_parser().parse_args(rest))
    if command == "train":
        return train_command(build_train_parser().parse_args(rest))
    if command == "submit":
        return submit_network(build_submit_parser().parse_args(rest))
    if command == "inspect":
        return inspect_network(build_inspect_parser().parse_args(rest))
    build_parser().error(f"unknown command {command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
