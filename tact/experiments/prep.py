#!/usr/bin/env python3
"""Build compact numpy feature tensors from an anchored SCENT dataset.

Outputs one .npz per split with sparse active-row indices per perspective,
the 8 HCE concept anchors, white-relative teacher score, game result, and a
few position metadata fields for router experiments.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

INPUT_PAD = 901
MAX_ROWS = 64
PIECE_TYPE = {"p": 0, "n": 1, "b": 2, "r": 3, "q": 4, "k": 5}
# base row for own-side piece of each type; opponent base is derived as well
BASE_OWN = {"p": 0, "n": 128, "b": 256, "r": 384, "q": 512, "k": 640}
ENEMY_OFFSET = {"p": 64, "n": 64, "b": 64, "r": 64, "q": 64, "k": 64}


def parse_fen(fen: str):
    fields = fen.split()
    board = fields[0]
    stm_white = len(fields) < 2 or fields[1] != "b"
    castling = fields[2] if len(fields) > 2 else "-"
    ep = fields[3] if len(fields) > 3 else "-"
    pieces = []  # (sq, is_white, kind_idx, kind_char)
    rank = 7
    file = 0
    for ch in board:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            kind = ch.lower()
            pieces.append((rank * 8 + file, ch.isupper(), PIECE_TYPE[kind], kind))
            file += 1
    return pieces, stm_white, castling, ep


def active_rows(pieces, perspective_white: bool):
    rows = []
    counts = [0] * 12
    for sq, white, kind_idx, kind in pieces:
        own = white == perspective_white
        base = BASE_OWN[kind] + (0 if own else ENEMY_OFFSET[kind])
        rel_sq = sq if perspective_white else sq ^ 56
        rows.append(base + rel_sq)
        counts[kind_idx + (0 if own else 6)] += 1
    for rt, c in enumerate(counts):
        rows.append(768 + rt * 11 + (c if c < 10 else 10))
    rows.append(900)
    return rows


def castling_code(castling: str) -> int:
    code = 0
    if "K" in castling:
        code |= 1
    if "Q" in castling:
        code |= 2
    if "k" in castling:
        code |= 4
    if "q" in castling:
        code |= 8
    return code


def build(path: Path, out: Path, limit: int | None = None):
    n = 0
    kept = 0
    skipped_mate = 0
    idx_stm = np.full((1, 0), 0, dtype=np.int16)  # replaced by lists
    stm_list = []
    ntm_list = []
    anchors_list = []
    scores_list = []
    results_list = []
    meta_list = []  # piece_count, bucket, castling, stm_white, wmg, bmg, ...
    fens = []
    t0 = time.time()
    with path.open() as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            n += 1
            if limit is not None and kept >= limit:
                break
            base, anc = line.rstrip("\n").rsplit("\t", 1)
            parts = base.split("|")
            fen = parts[0].strip()
            score = int(parts[1].strip())
            result_tok = parts[2].strip() if len(parts) > 2 else "1/2-1/2"
            if abs(score) >= 20000:
                skipped_mate += 1
                continue
            a = [int(x) for x in anc.split(",")]
            pieces, stm_white, castling, ep = parse_fen(fen)
            rs = active_rows(pieces, stm_white)
            rn = active_rows(pieces, not stm_white)
            if len(rs) > MAX_ROWS or len(rn) > MAX_ROWS:
                continue
            stm_list.append(rs)
            ntm_list.append(rn)
            anchors_list.append(a[:8])
            scores_list.append(score)
            if result_tok == "1-0":
                results_list.append(1.0)
            elif result_tok == "0-1":
                results_list.append(-1.0)
            else:
                results_list.append(0.0)
            pc = len(pieces)
            bucket = max(0, min(7, (pc - 2) // 4))
            ccode = castling_code(castling)
            # material balance in centipawn units for metadata
            vals = {0: 0, 1: 320, 2: 330, 3: 500, 4: 900, 5: 0}
            mat = 0
            for sq, white, kidx, kind in pieces:
                mat += (vals[kidx] if white else -vals[kidx])
            meta_list.append(
                (
                    pc,
                    bucket,
                    ccode,
                    1 if stm_white else 0,
                    a[8],
                    a[0],
                    a[1],
                    a[2],
                    a[3],
                    a[4],
                    a[5],
                    a[6],
                    a[7],
                    mat,
                )
            )
            kept += 1
    del idx_stm
    count = len(stm_list)
    maxr = max(max(len(x) for x in stm_list), max(len(x) for x in ntm_list))
    idx_stm = np.full((count, maxr), INPUT_PAD, dtype=np.int16)
    idx_ntm = np.full((count, maxr), INPUT_PAD, dtype=np.int16)
    for i, (rs, rn) in enumerate(zip(stm_list, ntm_list)):
        idx_stm[i, : len(rs)] = rs
        idx_ntm[i, : len(rn)] = rn
    np.savez(
        out,
        idx_stm=idx_stm,
        idx_ntm=idx_ntm,
        anchors=np.asarray(anchors_list, dtype=np.float32),
        scores=np.asarray(scores_list, dtype=np.float32),
        results=np.asarray(results_list, dtype=np.float32),
        meta=np.asarray(meta_list, dtype=np.int32),
    )
    print(
        f"{path.name}: read {n} kept {kept} skipped_mate {skipped_mate} "
        f"max_rows {maxr} shape {idx_stm.shape} time {time.time()-t0:.1f}s"
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for split in ("train", "val"):
        build(root / f"{split}.anchors.txt", root / f"{split}.npz")
