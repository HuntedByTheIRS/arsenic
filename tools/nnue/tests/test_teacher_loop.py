#!/usr/bin/env python3
"""Tests for the network-as-teacher self-play loop driver.

Run with:

  ~/.venvs/nnue/bin/python tools/nnue/tests/test_teacher_loop.py

The tests use a fake command runner, so they do not need the Rust trainer,
CUDA, engine binaries, or a GPU.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NNUE = ROOT / "tools" / "nnue"
sys.path.insert(0, str(NNUE))

import teacher_loop  # noqa: E402


DATAGEN_TEXT = (
    "datagen 10/10 games, 1000 positions\n"
    "wrote build/nnue/teacher/iter_000/generated.axcp with 1000 positions "
    "(1000 appended in 1 shard(s), 5 duplicates skipped, 1005 sampled from "
    "10 self-play games)\n"
)

VALIDATE_TEXT = (
    "positions=16864 hidden=512 buckets=8 eval_scale=400 wdl=0\n"
    "loss=0.002246 loss_nonmate=0.002100 loss_clip2000=0.002200 "
    "loss_clip2000_nonmate=0.002100 cp_mae=80.00 cp_mae_nonmate=78.87 "
    "cp_rmse_nonmate=132.24 corr_nonmate=0.9833 mate_threshold=29000 "
    "mate_labels=12 clipped_10000=0\n"
)

EXPORT_TEXT = (
    "wrote build/nnue/teacher/iter_000/candidate.nnue (803904 bytes): "
    "format=v4 hidden=512 buckets=8 eval_scale=400 (q8=102400) "
    "max_output_weight=60 output_weight_near_limit=0 "
    "output_weight_at_limit=0 output_weight_above_limit=0 "
    "sha256=abc123 checksum=1a2b3c4d\n"
)

MATCH_TEXT = (
    "Match: arsenic (tc 5+0.05) vs arsenic (tc 5+0.05)\n"
    "Games: 100 (A white on odd games)\n"
    "arsenic wins: 30, draws: 50, arsenic wins: 20\n"
    "Score (arsenic): 55/100 (55.0%)\n"
    "Score 95% CI (arsenic): 45.2% to 64.4% (margin +/- 9.6 pp)\n"
    "Elo difference (arsenic - arsenic, 400 scale): +34.8\n"
    "Elo difference 95% CI (arsenic - arsenic, 400 scale): -33.7 to +103.3 "
    "(margin +/- 68.6)\n"
    "SPRT: accept H1 after 100 games (LLR +3.01 >= upper +2.94; elo0=0, "
    "elo1=10, alpha=0.05, beta=0.05)\n"
    "Total time: 12.3s\n"
)

OVERLAP_TEXT = (
    "lines=20 unique_board_keys=20 duplicate_lines=0 target=data "
    "target_records=900 matched_lines=0 matched_unique_keys=0 "
    "disjoint_lines=20 overlap_fraction=0.000000\n"
)

TRAIN_TEXT = (
    "superbatch 1 | time 0.1s | running loss 0.003000 | 7000000 pos/sec | "
    "total time 0.1s\n"
    "Saved [teacher_v4_512_iter0-1]\n"
    "Total Training Time: 0h 0m 1s\n"
)


class ParseTests(unittest.TestCase):
    def test_datagen_output(self) -> None:
        stats = teacher_loop.parse_datagen_output(DATAGEN_TEXT)
        self.assertEqual(stats["positions"], 1000)
        self.assertEqual(stats["games"], 10)
        self.assertEqual(stats["duplicates_skipped"], 5)

    def test_validate_output(self) -> None:
        metrics = teacher_loop.parse_validate_output(VALIDATE_TEXT)
        self.assertEqual(metrics["positions"], 16864)
        self.assertEqual(metrics["hidden"], 512)
        self.assertAlmostEqual(metrics["loss_nonmate"], 0.002100)
        self.assertAlmostEqual(metrics["cp_mae_nonmate"], 78.87)
        self.assertAlmostEqual(metrics["corr_nonmate"], 0.9833)

    def test_export_output(self) -> None:
        metrics = teacher_loop.parse_export_output(EXPORT_TEXT)
        self.assertEqual(metrics["bytes"], 803904)
        self.assertEqual(metrics["format"], "v4")
        self.assertEqual(metrics["hidden"], 512)
        self.assertEqual(metrics["buckets"], 8)
        self.assertEqual(metrics["output_weight_above_limit"], 0)
        self.assertEqual(metrics["sha256"], "abc123")

    def test_overlap_output(self) -> None:
        metrics = teacher_loop.parse_overlap_output(OVERLAP_TEXT)
        self.assertEqual(metrics["lines"], 20)
        self.assertEqual(metrics["matched_lines"], 0)
        self.assertEqual(metrics["disjoint_lines"], 20)

    def test_match_output_accept_h1(self) -> None:
        metrics = teacher_loop.parse_match_output(MATCH_TEXT)
        self.assertEqual(metrics["games"], 100)
        self.assertAlmostEqual(metrics["score_fraction"], 0.55)
        self.assertAlmostEqual(metrics["elo"], 34.8)
        self.assertEqual(metrics["sprt"]["decision"], "accept_h1")
        self.assertAlmostEqual(metrics["sprt"]["llr"], 3.01)

    def test_match_output_accept_h0_and_continue(self) -> None:
        text = MATCH_TEXT.replace(
            "accept H1 after 100 games (LLR +3.01 >= upper +2.94",
            "accept H0 after 40 games (LLR -3.20 <= lower -2.94",
        )
        metrics = teacher_loop.parse_match_output(text)
        self.assertEqual(metrics["sprt"]["decision"], "accept_h0")
        self.assertEqual(metrics["sprt"]["games"], 40)
        text = MATCH_TEXT.replace(
            "accept H1 after 100 games (LLR +3.01 >= upper +2.94",
            "continue after 100 games (LLR +0.10 within [-2.94, +2.94]",
        )
        metrics = teacher_loop.parse_match_output(text)
        self.assertEqual(metrics["sprt"]["decision"], "continue")

    def test_training_output(self) -> None:
        metrics = teacher_loop.parse_training_output(TRAIN_TEXT)
        self.assertEqual(metrics["reported_total_seconds"], 1)
        self.assertAlmostEqual(metrics["final_running_loss"], 0.003)
        self.assertEqual(metrics["reported_positions_per_second"], 7_000_000)
        self.assertEqual(metrics["checkpoints_saved"], 1)

    def test_tactics_output_pass_and_fail(self) -> None:
        passed = teacher_loop.parse_tactics_output(
            "PASS  1. back-rank rook mate: bestmove a1a8 (mate 1)\n"
            "Summary: 28 passed, 0 failed of 28 in 1.0s\n"
            "Gate: PASS\n"
        )
        self.assertTrue(passed["passed"])
        self.assertEqual(passed["gate"], "PASS")
        self.assertEqual(passed["passed_positions"], 28)
        self.assertEqual(passed["failed"], 0)
        self.assertEqual(passed["failed_positions"], [])

        failed = teacher_loop.parse_tactics_output(
            "FAIL 20. Rudim loss 4dk7BLDt: 12...c5 blunder: "
            "bestmove c6c5 is forbidden, allowed e6e5/h7h6 (cp 26)\n"
            "Summary: 27 passed, 1 failed of 28 in 1.0s\n"
            "Gate: FAIL\n"
        )
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["gate"], "FAIL")
        self.assertEqual(failed["failed"], 1)
        self.assertEqual(
            failed["failed_positions"],
            [
                {
                    "index": 20,
                    "name": "Rudim loss 4dk7BLDt: 12...c5 blunder",
                    "detail": "bestmove c6c5 is forbidden, allowed e6e5/h7h6 (cp 26)",
                }
            ],
        )

    def test_make_validation_output(self) -> None:
        metrics = teacher_loop.parse_make_validation_output(
            "wrote 20 positions to /tmp/val.txt (sha256 deadbeef, matched 3 lines)\n"
        )
        self.assertEqual(metrics["positions"], 20)
        self.assertEqual(metrics["sha256"], "deadbeef")
        self.assertEqual(metrics["matched_lines"], 3)


class CommandTests(unittest.TestCase):
    def make_config(self, temporary: str, *extra: str):
        base = Path(temporary) / "base.nnue"
        base.write_bytes(b"base")
        parser = teacher_loop.build_parser()
        config = parser.parse_args(
            [
                "--work-dir",
                str(Path(temporary) / "work"),
                "--base-net",
                str(base),
                "--python",
                str(Path(temporary) / "python"),
                "--datagen",
                str(Path(temporary) / "datagen"),
                "--axcp",
                str(Path(temporary) / "axcp"),
                "--bullet",
                str(Path(temporary) / "arsenic-bullet"),
                "--arsenic",
                str(Path(temporary) / "arsenic"),
                *extra,
            ]
        )
        return config, base

    def test_datagen_command_uses_network_teacher_and_deep_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config, base = self.make_config(
                temporary,
                "--games",
                "500",
                "--depth",
                "4",
                "--label-depth",
                "6",
                "--workers",
                "4",
            )
            command = teacher_loop.build_datagen_command(
                config, base, Path(temporary) / "gen.axcp", 1234
            )
        self.assertEqual(command[0], str(Path(temporary) / "datagen"))
        self.assertIn("--format", command)
        self.assertEqual(command[command.index("--format") + 1], "axcp")
        self.assertEqual(command[command.index("--eval") + 1], "nnue")
        self.assertEqual(command[command.index("--net") + 1], str(base))
        self.assertEqual(command[command.index("--depth") + 1], "4")
        self.assertEqual(command[command.index("--label-depth") + 1], "6")
        self.assertEqual(command[command.index("--workers") + 1], "4")
        self.assertEqual(command[command.index("--seed") + 1], "1234")

    def test_curate_command_omits_mirror_and_shuffles(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config, _ = self.make_config(temporary)
            command = teacher_loop.build_curate_command(
                config,
                Path(temporary) / "decoded.data",
                Path(temporary) / "curated.data",
                Path(temporary) / "curation.json",
            )
        self.assertIn("--curate", command)
        self.assertIn("--dedup", command)
        self.assertIn("--drop-mates", command)
        self.assertIn("--shuffle-seed", command)
        self.assertNotIn("--mirror", command)
        self.assertEqual(command[command.index("--shuffle-seed") + 1], "1")

    def test_train_command_uses_recipe_and_established_recipe(self) -> None:
        class Plan:
            superbatches = 12
            batch_size = 16384
            batches_per_superbatch = 847

        with tempfile.TemporaryDirectory() as temporary:
            config, _ = self.make_config(temporary)
            command = teacher_loop.build_train_command(
                config,
                Path(temporary) / "curated.data",
                Path(temporary) / "bullet",
                "teacher_v4_512_iter0",
                Plan(),
            )
        self.assertEqual(command[0], str(Path(temporary) / "arsenic-bullet"))
        self.assertEqual(command[command.index("--hidden") + 1], "512")
        self.assertEqual(command[command.index("--superbatches") + 1], "12")
        self.assertEqual(command[command.index("--batches-per-superbatch") + 1], "847")
        self.assertEqual(command[command.index("--batch-size") + 1], "16384")
        self.assertEqual(command[command.index("--lr") + 1], "0.001")
        self.assertEqual(command[command.index("--final-lr") + 1], "0.00001")
        self.assertEqual(command[command.index("--lr-schedule") + 1], "cosine")
        self.assertEqual(command[command.index("--wdl") + 1], "0.0")
        self.assertEqual(command[command.index("--eval-scale") + 1], "400")
        self.assertEqual(command[command.index("--threads") + 1], "4")
        self.assertEqual(command[command.index("--format") + 1], "v4")

    def test_recipe_low_data_and_explicit_target(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config, _ = self.make_config(temporary, "--batch-size", "1000")
            plan = teacher_loop.compute_iteration_recipe(config, 200_000)
            self.assertEqual(plan.target_positions, 5_500_000)
            self.assertEqual(plan.batch_size, 1000)
            config, _ = self.make_config(
                temporary,
                "--profile",
                "default",
                "--target-positions",
                "50000",
                "--batch-size",
                "1000",
            )
            plan = teacher_loop.compute_iteration_recipe(config, 900)
            self.assertEqual(plan.target_positions, 50_000)
            self.assertEqual(plan.superbatches, 50)

    def test_make_validation_command_requests_mirror_disjoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config, _ = self.make_config(temporary, "--workers", "4")
            command = teacher_loop.build_make_validation_command(
                config,
                Path(temporary) / "curated.data",
                Path(temporary) / "val.txt",
                Path(temporary) / "val.json",
            )
        self.assertIn("--allow-mismatch", command)
        self.assertIn("--mirror-disjoint", command)
        self.assertEqual(command[command.index("--data") + 1],
                         str(Path(temporary) / "curated.data"))
        self.assertEqual(command[command.index("--workers") + 1], "4")

    def test_match_command_gates_candidate_against_base(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config, base = self.make_config(
                temporary,
                "--tc",
                "5+0.05",
                "--match-games",
                "80",
                "--match-parallel",
                "2",
                "--sprt",
                "0",
                "10",
            )
            candidate = Path(temporary) / "candidate.nnue"
            gate = Path(temporary) / "match.py"
            command = teacher_loop.build_match_command(
                config, candidate, base, gate
            )
        self.assertEqual(command[1], str(gate))
        self.assertEqual(command[command.index("--a-tc") + 1], "5+0.05")
        self.assertEqual(command[command.index("--b-tc") + 1], "5+0.05")
        self.assertEqual(command[command.index("--games") + 1], "80")
        self.assertEqual(command[command.index("--parallel") + 1], "2")
        self.assertIn(f"EvalFile={candidate}", command)
        self.assertIn(f"EvalFile={base}", command)
        self.assertIn("Threads=1", command)
        self.assertIn("--sprt", command)
        self.assertEqual(command[command.index("--sprt") + 1], "0.0")
        self.assertEqual(command[command.index("--sprt") + 2], "10.0")

    def test_tactics_command_uses_eval_file_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config, _ = self.make_config(
                temporary, "--tactics-depth", "10", "--tactics-timeout", "12.5"
            )
            candidate = Path(temporary) / "candidate.nnue"
            tool = Path(temporary) / "tools" / "tactics.py"
            command = teacher_loop.build_tactics_command(config, candidate, tool)
        self.assertEqual(command[0], str(Path(temporary) / "python"))
        self.assertEqual(command[1], str(tool))
        self.assertEqual(command[command.index("--engine") + 1],
                         str(Path(temporary) / "arsenic"))
        self.assertEqual(command[command.index("--eval-file") + 1], str(candidate))
        self.assertEqual(command[command.index("--depth") + 1], "10")
        self.assertEqual(command[command.index("--timeout") + 1], "12.5")

    def test_resolve_tactics_tool_default_and_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tool = teacher_loop.resolve_tactics_tool(None, root)
            self.assertEqual(tool, root / "tools" / "tactics.py")
            explicit = root / "custom_tactics.py"
            self.assertEqual(
                teacher_loop.resolve_tactics_tool(explicit, root), explicit
            )

    def test_validate_config_rejects_bad_tactics_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config, _ = self.make_config(temporary, "--tactics-depth", "0")
            parser = teacher_loop.build_parser()
            with self.assertRaises(SystemExit):
                teacher_loop.validate_config(config, parser)
            config, _ = self.make_config(temporary, "--tactics-timeout", "0")
            with self.assertRaises(SystemExit):
                teacher_loop.validate_config(config, parser)

    def test_gate_tool_prefers_tools_gate_py_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "tools").mkdir()
            (root / "tools" / "match.py").write_text("", encoding="utf-8")
            tool, is_gate = teacher_loop.resolve_gate_tool(None, root)
            self.assertEqual(tool, root / "tools" / "match.py")
            self.assertFalse(is_gate)
            (root / "tools" / "gate.py").write_text("", encoding="utf-8")
            tool, is_gate = teacher_loop.resolve_gate_tool(None, root)
            self.assertEqual(tool, root / "tools" / "gate.py")
            self.assertTrue(is_gate)
            explicit = root / "tools" / "match.py"
            tool, is_gate = teacher_loop.resolve_gate_tool(explicit, root)
            self.assertEqual(tool, explicit)
            self.assertFalse(is_gate)


class FakeRunner:
    """Create the artifacts each script would produce and echo its summary."""

    def __init__(
        self,
        decisions: list[str] | None = None,
        tactics_results: list[bool] | None = None,
    ) -> None:
        self.commands: list[list[str]] = []
        self.decisions = list(decisions or ["accept_h1"])
        self.match_index = 0
        self.tactics_results = list(tactics_results or [True])
        self.tactics_index = 0

    def __call__(self, command: list[str], log_path: Path):
        self.commands.append([str(part) for part in command])
        program = Path(command[0]).name
        script = Path(command[1]).name if len(command) > 1 else ""

        def option(flag: str) -> str:
            return command[command.index(flag) + 1]

        if program == "datagen":
            output = Path(option("--out"))
            output.mkdir(parents=True, exist_ok=True)
            (output / "manifest.json").write_text(
                json.dumps({"positions": 1000}), encoding="utf-8"
            )
            text = (
                f"wrote {output} with 1000 positions (1000 appended in 1 shard(s), "
                "5 duplicates skipped, 1005 sampled from 10 self-play games)\n"
            )
            return 0, text, 0.5
        if program == "axcp":
            output = Path(option("--output"))
            output.write_bytes(b"\0" * (1000 * 32))
            return 0, f"decoded 1000 records to {output}\n", 0.1
        if program == "arsenic-bullet":
            out_dir = Path(option("--out-dir"))
            net_id = option("--net-id")
            superbatches = option("--superbatches")
            checkpoint = out_dir / f"{net_id}-{superbatches}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            (checkpoint / "quantised.bin").write_bytes(b"Q" * 64)
            return 0, f"Saved [{net_id}-{superbatches}]\n" + TRAIN_TEXT, 0.4
        if script == "bullet_data.py":
            output = Path(command[-1])
            stats_path = Path(option("--stats"))
            payload = b"\0" * (900 * 32)
            output.write_bytes(payload)
            stats = {
                "input_records": 1000,
                "output_records": 900,
                "duplicates_removed": 60,
                "mate_labels_removed": 40,
                "mirrored_records_added": 0,
                "shuffle_seed": 1,
                "output_sha256": hashlib.sha256(payload).hexdigest(),
            }
            stats_path.write_text(json.dumps(stats), encoding="utf-8")
            return 0, f"curated 1000 -> 900 records to {output}\n", 0.2
        if script == "bullet_export.py":
            output = Path(command[3])
            payload = b"CANDIDATE-NET"
            output.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            text = (
                f"wrote {output} ({len(payload)} bytes): format=v4 hidden=512 "
                "buckets=8 eval_scale=400 (q8=102400) max_output_weight=50 "
                "output_weight_near_limit=0 output_weight_at_limit=0 "
                f"output_weight_above_limit=0 sha256={digest} checksum=00000000\n"
            )
            return 0, text, 0.1
        if script == "make_validation_set.py":
            output = Path(option("--out"))
            stats_path = Path(option("--stats"))
            lines = [
                f"4k3/8/8/8/8/8/8/4K{i} w - - 0 1 | 10 | 0.5" for i in range(20)
            ]
            payload = ("\n".join(lines) + "\n").encode("utf-8")
            output.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            stats_path.write_text(
                json.dumps(
                    {
                        "output": {
                            "path": str(output),
                            "lines": 20,
                            "sha256": digest,
                        }
                    }
                ),
                encoding="utf-8",
            )
            return (
                0,
                f"wrote 20 positions to {output} (sha256 {digest}, matched 3 lines)\n",
                0.3,
            )
        if script == "check_overlap.py":
            stats_path = Path(option("--stats"))
            stats_path.write_text(
                json.dumps({"matched_lines": 0, "disjoint_lines": 20}),
                encoding="utf-8",
            )
            return 0, OVERLAP_TEXT, 0.1
        if script == "validate.py":
            net = option("--net")
            if "candidate" in Path(net).name:
                loss, mae = "0.002000", "70.00"
            else:
                loss, mae = "0.002200", "75.00"
            text = (
                "positions=20 hidden=512 buckets=8 eval_scale=400 wdl=0\n"
                f"loss={loss} loss_nonmate={loss} loss_clip2000={loss} "
                f"loss_clip2000_nonmate={loss} cp_mae={mae} "
                f"cp_mae_nonmate={mae} cp_rmse_nonmate=120.00 "
                "corr_nonmate=0.9800 mate_threshold=29000 mate_labels=0 "
                "clipped_10000=0\n"
            )
            return 0, text, 0.2
        if script == "tactics.py":
            passed = self.tactics_results[
                min(self.tactics_index, len(self.tactics_results) - 1)
            ]
            self.tactics_index += 1
            if passed:
                text = (
                    f"Engine: {option('--engine')}, depth {option('--depth')}, "
                    f"options: EvalFile={option('--eval-file')}\n"
                    "PASS  1. back-rank rook mate: bestmove a1a8 (mate 1)\n"
                    "Summary: 28 passed, 0 failed of 28 in 0.5s\n"
                    "Gate: PASS\n"
                )
                return 0, text, 0.2
            text = (
                f"Engine: {option('--engine')}, depth {option('--depth')}, "
                f"options: EvalFile={option('--eval-file')}\n"
                "PASS  1. back-rank rook mate: bestmove a1a8 (mate 1)\n"
                "FAIL 20. Rudim loss 4dk7BLDt: 12...c5 blunder: "
                "bestmove c6c5 is forbidden, allowed e6e5/h7h6 (cp 26)\n"
                "Summary: 27 passed, 1 failed of 28 in 0.5s\n"
                "Gate: FAIL\n"
            )
            return 1, text, 0.2
        if script in ("match.py", "gate.py"):
            decision = self.decisions[min(self.match_index, len(self.decisions) - 1)]
            self.match_index += 1
            label = {
                "accept_h1": "accept H1",
                "accept_h0": "accept H0",
                "continue": "continue",
            }[decision]
            if decision == "accept_h1":
                score, percent, elo, relation = "55/100", "55.0", "+34.8", "LLR +3.01 >= upper +2.94"
            elif decision == "accept_h0":
                score, percent, elo, relation = "42/100", "42.0", "-55.6", "LLR -3.05 <= lower -2.94"
            else:
                score, percent, elo, relation = "50/100", "50.0", "0.0", "LLR +0.10 within [-2.94, +2.94]"
            text = (
                "Match: arsenic (tc 5+0.05) vs arsenic (tc 5+0.05)\n"
                "Games: 100 (A white on odd games)\n"
                "Score (arsenic): " + score + " (" + percent + "%)\n"
                f"Elo difference (arsenic - arsenic, 400 scale): {elo}\n"
                f"SPRT: {label} after 100 games ({relation}; elo0=0, elo1=10, "
                "alpha=0.05, beta=0.05)\n"
            )
            return 0, text, 0.5
        raise AssertionError(f"unexpected command: {command}")


class PipelineTests(unittest.TestCase):
    def make_config(self, temporary: Path, *extra: str):
        base = temporary / "base.nnue"
        base.write_bytes(b"BASE-NET")
        parser = teacher_loop.build_parser()
        return parser.parse_args(
            [
                "--work-dir",
                str(temporary / "work"),
                "--base-net",
                str(base),
                "--python",
                str(temporary / "python"),
                "--datagen",
                str(temporary / "datagen"),
                "--axcp",
                str(temporary / "axcp"),
                "--bullet",
                str(temporary / "arsenic-bullet"),
                "--arsenic",
                str(temporary / "arsenic"),
                "--openings",
                str(temporary / "openings.txt"),
                "--profile",
                "default",
                "--target-positions",
                "50000",
                "--batch-size",
                "1000",
                "--hidden",
                "512",
                "--buckets",
                "8",
                "--games",
                "10",
                "--workers",
                "2",
                *extra,
            ]
        )

    def test_two_iterations_promote_then_keep_teacher(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temporary = Path(temp)
            config = self.make_config(
                temporary,
                "--iterations",
                "2",
                "--sprt",
                "0",
                "10",
                "--tc",
                "5+0.05",
                "--match-games",
                "100",
            )
            runner = FakeRunner(["accept_h1", "accept_h0"])
            summary = teacher_loop.run_loop(config, runner)
            self.assertEqual(len(summary["iterations"]), 2)
            first, second = summary["iterations"]
            self.assertTrue(first["promoted"])
            self.assertFalse(second["promoted"])
            first_candidate = temporary / "work" / "iter_000" / "candidate.nnue"
            self.assertEqual(Path(first["next_base_net"]), first_candidate)
            self.assertEqual(Path(second["base_net"]), first_candidate)
            self.assertEqual(Path(second["next_base_net"]), first_candidate)
            self.assertEqual(Path(summary["final_base_net"]), first_candidate)
            self.assertEqual(first["seed"], config.seed)
            self.assertEqual(second["seed"], config.seed + 1)
            self.assertEqual(first["generation"]["positions"], 1000)
            self.assertAlmostEqual(first["generation"]["positions_per_second"], 2000.0)
            self.assertEqual(first["curation"]["curated_positions"], 900)
            self.assertEqual(first["recipe"]["target_positions"], 50_000)
            self.assertEqual(first["recipe"]["superbatches"], 50)
            self.assertEqual(first["validation_set"]["positions"], 20)
            self.assertEqual(first["validation_set"]["overlap"]["matched_lines"], 0)
            self.assertLess(
                first["validation"]["candidate"]["cp_mae_nonmate"],
                first["validation"]["base"]["cp_mae_nonmate"],
            )
            self.assertEqual(first["match"]["decision"], "accept_h1")
            self.assertEqual(second["match"]["decision"], "accept_h0")
            self.assertTrue(first["tactics"]["passed"])
            self.assertEqual(first["tactics"]["gate"], "PASS")
            self.assertEqual(first["tactics"]["failed_positions"], [])
            self.assertEqual(first["tactics"]["depth"], 12)
            self.assertIn("--eval-file", first["tactics"]["command"])
            self.assertIn(
                str(first_candidate),
                first["tactics"]["command"],
            )
            tactics_command = next(
                command
                for command in runner.commands
                if Path(command[1]).name == "tactics.py"
            )
            self.assertEqual(
                tactics_command[tactics_command.index("--eval-file") + 1],
                str(first_candidate),
            )

            iter_dir = temporary / "work" / "iter_000"
            for name in (
                "iteration.json",
                "recipe.json",
                "curated.data",
                "candidate.nnue",
                "val_deep_disjoint.txt",
                "generate.log",
                "train.log",
                "validate_candidate.log",
                "match.log",
                "tactics.log",
            ):
                self.assertTrue((iter_dir / name).is_file(), name)
            summary_path = temporary / "work" / "teacher_loop.json"
            saved = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["final_base_net"], str(first_candidate))
            # Candidate export hash was verified against the exporter report.
            self.assertIn("actual_sha256", first["export"])

    def test_stop_on_gate_fail_ends_loop(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temporary = Path(temp)
            config = self.make_config(
                temporary,
                "--iterations",
                "3",
                "--stop-on-gate-fail",
                "--sprt",
                "0",
                "10",
            )
            runner = FakeRunner(["accept_h0"])
            summary = teacher_loop.run_loop(config, runner)
            self.assertEqual(len(summary["iterations"]), 1)
            self.assertFalse(summary["iterations"][0]["promoted"])
            self.assertEqual(
                Path(summary["final_base_net"]), temporary / "base.nnue"
            )

    def test_tactics_gate_failure_blocks_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temporary = Path(temp)
            config = self.make_config(
                temporary,
                "--sprt",
                "0",
                "10",
                "--match-games",
                "100",
            )
            runner = FakeRunner(["accept_h1"], tactics_results=[False])
            summary = teacher_loop.run_loop(config, runner)
            record = summary["iterations"][0]
            self.assertFalse(record["promoted"])
            self.assertTrue(record["match"]["match_passed"])
            self.assertFalse(record["match"]["tactics_passed"])
            self.assertEqual(record["match"]["verdict"], "rejected")
            self.assertEqual(
                Path(record["next_base_net"]), temporary / "base.nnue"
            )
            self.assertEqual(
                Path(summary["final_base_net"]), temporary / "base.nnue"
            )
            tactics = record["tactics"]
            self.assertFalse(tactics["passed"])
            self.assertEqual(tactics["verdict"], "failed")
            self.assertEqual(tactics["gate"], "FAIL")
            self.assertEqual(tactics["returncode"], 1)
            self.assertEqual(
                tactics["failed_positions"],
                [
                    {
                        "index": 20,
                        "name": "Rudim loss 4dk7BLDt: 12...c5 blunder",
                        "detail": (
                            "bestmove c6c5 is forbidden, allowed e6e5/h7h6 (cp 26)"
                        ),
                    }
                ],
            )
            iter_dir = temporary / "work" / "iter_000"
            self.assertTrue((iter_dir / "tactics.log").is_file())
            saved = json.loads(
                (iter_dir / "iteration.json").read_text(encoding="utf-8")
            )
            self.assertFalse(saved["promoted"])
            self.assertFalse(saved["tactics"]["passed"])
            self.assertEqual(
                saved["tactics"]["failed_positions"],
                tactics["failed_positions"],
            )
            self.assertEqual(saved["tactics"]["command"], tactics["command"])
            self.assertEqual(saved["tactics"]["log"], str(iter_dir / "tactics.log"))
            self.assertIn("--eval-file", saved["tactics"]["command"])
            self.assertNotIn(
                str(temporary / "work" / "iter_000" / "candidate.nnue"),
                str(Path(summary["final_base_net"])),
            )

    def test_tactics_gate_failure_stops_chain_on_gate_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temporary = Path(temp)
            config = self.make_config(
                temporary,
                "--iterations",
                "2",
                "--stop-on-gate-fail",
                "--sprt",
                "0",
                "10",
            )
            runner = FakeRunner(
                ["accept_h1", "accept_h1"], tactics_results=[False, True]
            )
            summary = teacher_loop.run_loop(config, runner)
            self.assertEqual(len(summary["iterations"]), 1)
            self.assertFalse(summary["iterations"][0]["promoted"])
            self.assertEqual(
                Path(summary["final_base_net"]), temporary / "base.nnue"
            )

    def test_tactics_pass_requires_match_gate_too(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temporary = Path(temp)
            config = self.make_config(
                temporary, "--sprt", "0", "10", "--match-games", "100"
            )
            runner = FakeRunner(["accept_h0"], tactics_results=[True])
            summary = teacher_loop.run_loop(config, runner)
            record = summary["iterations"][0]
            self.assertFalse(record["promoted"])
            self.assertTrue(record["tactics"]["passed"])
            self.assertFalse(record["match"]["match_passed"])
            self.assertEqual(record["match"]["decision"], "accept_h0")

    def test_provided_validation_set_runs_overlap_check(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temporary = Path(temp)
            val = temporary / "fixed_val.txt"
            val.write_text(
                "4k3/8/8/8/8/8/8/4K3 w - - 0 1 | 10 | 0.5\n", encoding="utf-8"
            )
            config = self.make_config(temporary, "--val", str(val))
            runner = FakeRunner(["accept_h0"])
            summary = teacher_loop.run_loop(config, runner)
            record = summary["iterations"][0]
            self.assertEqual(record["validation_set"]["source"], "provided")
            self.assertEqual(record["validation_set"]["positions"], 1)
            self.assertEqual(record["validation_set"]["overlap"]["matched_lines"], 0)
            self.assertNotIn(
                "make_validation_set.py",
                [Path(part).name for command in runner.commands for part in command],
            )

    def test_step_cache_reuses_matching_command(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            calls = {"count": 0}

            def runner(command, log_path):
                calls["count"] += 1
                output = work / "artifact.bin"
                output.write_bytes(b"data")
                return 0, "done\n", 0.25

            command = ["fake", "--out", str(work / "artifact.bin")]
            outputs = [work / "artifact.bin"]
            first = teacher_loop.run_cached(
                work, "step", command, outputs, runner=runner
            )
            second = teacher_loop.run_cached(
                work, "step", command, outputs, runner=runner
            )
            self.assertFalse(first.reused)
            self.assertTrue(second.reused)
            self.assertEqual(calls["count"], 1)
            self.assertAlmostEqual(second.seconds, 0.25)
            third = teacher_loop.run_cached(
                work, "step", command, outputs, force=True, runner=runner
            )
            self.assertFalse(third.reused)
            self.assertEqual(calls["count"], 2)

            # A changed input invalidates the cached step even with the same command.
            input_path = work / "input.data"
            input_path.write_bytes(b"first")
            command = ["fake", "--in", str(input_path), "--out", str(work / "artifact.bin")]
            teacher_loop.run_cached(
                work, "input_step", command, outputs, runner=runner, inputs=[input_path]
            )
            input_path.write_bytes(b"second-version")
            fourth = teacher_loop.run_cached(
                work, "input_step", command, outputs, runner=runner, inputs=[input_path]
            )
            self.assertFalse(fourth.reused)
            self.assertEqual(calls["count"], 4)


if __name__ == "__main__":
    unittest.main()
