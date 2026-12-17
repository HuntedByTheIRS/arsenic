"""Build a Search Prophet dataset from PGN positions and engine searches.

Each record stores cheap side-to-move features plus a shallow and deep search
score. The target is how far the deep score moves from the shallow score:
positions with a large gap are the ones worth marking as critical.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_NAMES, extract_features  # noqa: E402

_ENGINE = None
_ENGINE_PATH = ""
_SHALLOW = 4
_DEEP = 8
_THRESHOLD = 150


def _init_worker(engine_path: str, shallow: int, deep: int, threshold: int) -> None:
    global _ENGINE, _ENGINE_PATH, _SHALLOW, _DEEP, _THRESHOLD
    _ENGINE_PATH = engine_path
    _SHALLOW = shallow
    _DEEP = deep
    _THRESHOLD = threshold
    _ENGINE = chess.engine.SimpleEngine.popen_uci(engine_path)
    try:
        _ENGINE.configure({"Hash": 32, "Threads": 1})
    except Exception:
        pass


def _analyse_worker(item: tuple[str, str, int]) -> dict | None:
    fen, game, ply = item
    board = chess.Board(fen)
    if board.is_game_over(claim_draw=False):
        return None
    try:
        shallow_info = _ENGINE.analyse(board, chess.engine.Limit(depth=_SHALLOW))
        deep_info = _ENGINE.analyse(board, chess.engine.Limit(depth=_DEEP))
    except chess.engine.EngineError:
        return None
    if "score" not in shallow_info or "score" not in deep_info:
        return None
    shallow_score = shallow_info["score"].pov(board.turn).score(mate_score=10000)
    deep_score = deep_info["score"].pov(board.turn).score(mate_score=10000)
    if shallow_score is None or deep_score is None:
        return None
    diff = abs(deep_score - shallow_score)
    diff = min(diff, 3000)
    return {
        "fen": fen,
        "game": game,
        "ply": ply,
        "features": extract_features(board),
        "shallow": shallow_score,
        "deep": deep_score,
        "diff": diff,
        "critical": int(diff >= _THRESHOLD),
    }


def _sample_positions(
    pgn_paths: list[str], max_positions: int, seed: int, min_ply: int, max_ply: int
) -> list[tuple[str, str, int]]:
    rng = random.Random(seed)
    samples: list[tuple[str, str, int]] = []
    seen: set[str] = set()
    games = 0
    for path in pgn_paths:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            while len(samples) < max_positions:
                game = chess.pgn.read_game(handle)
                if game is None:
                    break
                games += 1
                game_id = f"{path}:{games}"
                board = game.board()
                plies: list[tuple[str, str, int]] = []
                for index, move in enumerate(game.mainline_moves(), start=1):
                    board.push(move)
                    if index < min_ply or index > max_ply:
                        continue
                    if board.is_game_over(claim_draw=False):
                        break
                    key = board._transposition_key()
                    # Do not let thousands of near-identical early positions
                    # dominate the set.
                    if key in seen:
                        continue
                    if rng.random() < 0.35:
                        seen.add(key)
                        plies.append((board.fen(), game_id, index))
                rng.shuffle(plies)
                samples.extend(plies)
                if len(samples) >= max_positions:
                    break
            print(
                f"{path}: {games} game(s), {len(samples)} sampled position(s)",
                file=sys.stderr,
            )
    rng.shuffle(samples)
    return samples[:max_positions]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pgn", nargs="+", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-positions", type=int, default=2000)
    parser.add_argument("--shallow", type=int, default=4)
    parser.add_argument("--deep", type=int, default=8)
    parser.add_argument("--threshold", type=int, default=150)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--min-ply", type=int, default=12)
    parser.add_argument("--max-ply", type=int, default=120)
    args = parser.parse_args()

    samples = _sample_positions(
        args.pgn, args.max_positions, args.seed, args.min_ply, args.max_ply
    )
    print(f"analysing {len(samples)} position(s) with {args.workers} worker(s)", file=sys.stderr)
    written = 0
    critical = 0
    with open(args.out, "w", encoding="utf-8") as handle, mp.Pool(
        args.workers,
        initializer=_init_worker,
        initargs=(args.engine, args.shallow, args.deep, args.threshold),
    ) as pool:
        for record in pool.imap_unordered(_analyse_worker, samples, chunksize=4):
            if record is None:
                continue
            handle.write(json.dumps(record) + "\n")
            written += 1
            critical += record["critical"]
            if written % 100 == 0:
                print(
                    f"{written}/{len(samples)} written, critical={critical/written:.1%}",
                    file=sys.stderr,
                )
    meta = {
        "features": FEATURE_NAMES,
        "shallow": args.shallow,
        "deep": args.deep,
        "threshold": args.threshold,
        "positions": written,
        "critical": critical,
        "pgn": args.pgn,
    }
    with open(args.out + ".meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    print(
        f"wrote {written} record(s) to {args.out}; {critical} critical "
        f"({critical / max(written, 1):.1%})",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
