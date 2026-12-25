#!/usr/bin/env python3
"""Build compact feature arrays for TACT layouts from an anchored dataset.

Writes the same npz schema as prep.py (idx_stm, idx_ntm, anchors, scores,
results, meta) plus an optional ``fens`` text file in kept-position order.
TACT v1 uses rows 0..900 with the side-to-move row only in the moving
perspective; TACT v2 adds activity-motif rows 901..908.

``--select-legacy NPZ --limit N`` keeps the same deterministic training subset
that ``exp.py`` selected from the legacy ``train.npz`` (sorted RNG indices),
so TACT runs are comparable to the committed legacy controls.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

PIECE_TYPE = {"p": 0, "n": 1, "b": 2, "r": 3, "q": 4, "k": 5}
BASE_OWN = {"p": 0, "n": 128, "b": 256, "r": 384, "q": 512, "k": 640}
ENEMY_OFFSET = 64
MAX_ROWS = 49


def parse_fen(fen: str):
    fields = fen.split()
    board = fields[0]
    stm_white = len(fields) < 2 or fields[1] != "b"
    castling = fields[2] if len(fields) > 2 else "-"
    pieces = []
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
    return pieces, stm_white, castling


def active_rows(pieces, perspective_white: bool, stm_white: bool,
                layout: str) -> list[int]:
    rows = []
    counts = [0] * 12
    pawn_files = [[False] * 8 for _ in range(2)]
    rook_files = [[False] * 8 for _ in range(2)]
    for sq, white, kind_idx, kind in pieces:
        own = white == perspective_white
        base = BASE_OWN[kind] + (0 if own else ENEMY_OFFSET)
        rel_sq = sq if perspective_white else sq ^ 56
        rows.append(base + rel_sq)
        counts[kind_idx + (0 if own else 6)] += 1
        color_index = 0 if white else 1
        file = sq & 7
        if kind == "p":
            pawn_files[color_index][file] = True
        elif kind == "r":
            rook_files[color_index][file] = True
    for rt, count in enumerate(counts):
        rows.append(768 + rt * 11 + (count if count < 10 else 10))
    if perspective_white == stm_white:
        rows.append(900)
    if layout == "v2":
        own_color = 0 if perspective_white else 1
        for side, color_index in enumerate((own_color, 1 - own_color)):
            semi_open = 0
            rook_semi_open = False
            for file in range(8):
                if not pawn_files[color_index][file]:
                    semi_open += 1
                    if rook_files[color_index][file]:
                        rook_semi_open = True
            rows.append(901 + side * 3 + min(semi_open, 2))
            if rook_semi_open:
                rows.append(907 + side)
    return rows


def castling_code(castling: str) -> int:
    code = 0
    for char, bit in (("K", 1), ("Q", 2), ("k", 4), ("q", 8)):
        if char in castling:
            code |= bit
    return code


def parse_record(line: str, layout: str):
    base, anc = line.rstrip("\n").rsplit("\t", 1)
    parts = base.split("|")
    fen = parts[0].strip()
    score = int(parts[1].strip())
    result_tok = parts[2].strip() if len(parts) > 2 else "1/2-1/2"
    if abs(score) >= 20000:
        return None
    a = [int(x) for x in anc.split(",")]
    pieces, stm_white, castling = parse_fen(fen)
    rs = active_rows(pieces, stm_white, stm_white, layout)
    rn = active_rows(pieces, not stm_white, stm_white, layout)
    if len(rs) > MAX_ROWS or len(rn) > MAX_ROWS:
        return None
    if result_tok == "1-0":
        result = 1.0
    elif result_tok == "0-1":
        result = -1.0
    else:
        result = 0.0
    piece_count = len(pieces)
    bucket = max(0, min(7, (piece_count - 2) // 4))
    values = {0: 0, 1: 320, 2: 330, 3: 500, 4: 900, 5: 0}
    material = 0
    for _sq, white, kind_idx, _kind in pieces:
        material += values[kind_idx] if white else -values[kind_idx]
    meta = (
        piece_count,
        bucket,
        castling_code(castling),
        1 if stm_white else 0,
        a[8] if len(a) > 8 else 0,
        a[0],
        a[1],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7],
        material,
    )
    return rs, rn, a[:8], score, result, meta, fen


def build(path: Path, out: Path, layout: str, fens_path: Path | None,
          limit: int | None = None, legacy_npz: Path | None = None) -> None:
    pad = 901 if layout == "v1" else 909
    t0 = time.time()
    selected = None
    if legacy_npz is not None and limit is not None:
        legacy_count = len(np.load(legacy_npz, mmap_mode="r")["scores"])
        generator = np.random.default_rng(12345)
        selected = np.sort(generator.permutation(legacy_count)[:limit])
        total = int(selected.size)
    else:
        total = 0
        with path.open() as handle:
            for line in handle:
                if line.startswith("#") or not line.strip():
                    continue
                if parse_record(line, layout) is not None:
                    total += 1
                if limit is not None and total >= limit:
                    break
    idx_stm = np.full((total, MAX_ROWS), pad, dtype=np.int16)
    idx_ntm = np.full((total, MAX_ROWS), pad, dtype=np.int16)
    anchors = np.zeros((total, 8), dtype=np.float32)
    scores = np.zeros((total,), dtype=np.float32)
    results = np.zeros((total,), dtype=np.float32)
    meta = np.zeros((total, 14), dtype=np.int32)
    fens: list[str] = []
    max_rows = 0
    kept = 0
    written = 0
    select_pointer = 0
    with path.open() as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            parsed = parse_record(line, layout)
            if parsed is None:
                continue
            if selected is not None:
                if select_pointer >= selected.size or kept != selected[select_pointer]:
                    kept += 1
                    continue
                select_pointer += 1
            if written >= total:
                break
            rs, rn, anchor, score, result, row_meta, fen = parsed
            idx_stm[written, : len(rs)] = rs
            idx_ntm[written, : len(rn)] = rn
            anchors[written] = anchor
            scores[written] = score
            results[written] = result
            meta[written] = row_meta
            if fens_path is not None:
                fens.append(fen)
            max_rows = max(max_rows, len(rs), len(rn))
            written += 1
            kept += 1
    idx_stm = idx_stm[:written, :max_rows]
    idx_ntm = idx_ntm[:written, :max_rows]
    anchors = anchors[:written]
    scores = scores[:written]
    results = results[:written]
    meta = meta[:written]
    np.savez(
        out,
        idx_stm=idx_stm,
        idx_ntm=idx_ntm,
        anchors=anchors,
        scores=scores,
        results=results,
        meta=meta,
    )
    if fens_path is not None:
        fens_path.write_text("\n".join(fens) + "\n")
    print(
        f"{path.name}: layout {layout} kept {written} max_rows {max_rows} "
        f"shape {idx_stm.shape} time {time.time() - t0:.1f}s"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", choices=["v1", "v2"], default="v2")
    parser.add_argument("--fens", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--select-legacy", type=Path, default=None)
    args = parser.parse_args()
    limit = args.limit if args.limit > 0 else None
    build(
        args.input,
        args.output,
        args.layout,
        args.fens,
        limit,
        args.select_legacy,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
