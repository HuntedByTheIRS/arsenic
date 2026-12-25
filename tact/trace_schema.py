"""Shared TACT v1 layout, format, and quantization schema for Python tools."""

from __future__ import annotations

MAGIC = b"TACTNET\0"
FORMAT_VERSION = 1

EXTRACTOR_PIECE_SQUARE = 1
EXTRACTOR_PIECE_COUNT = 2
EXTRACTOR_SIDE_TO_MOVE = 3
EXTRACTOR_ACTIVITY_MOTIFS = 4
EXTRACTOR_VERSION_V1 = 1

PIECE_SQUARE_ROWS = 768
PIECE_COUNT_ROWS = 132
SIDE_TO_MOVE_ROWS = 1
ACTIVITY_MOTIF_ROWS = 8

MATERIAL_OFFSET = PIECE_SQUARE_ROWS
TEMPO_ROW = MATERIAL_OFFSET + PIECE_COUNT_ROWS
ACTIVITY_OFFSET = TEMPO_ROW + 1
BASE_INPUT_ROWS = TEMPO_ROW + 1
ACTIVITY_INPUT_ROWS = BASE_INPUT_ROWS + ACTIVITY_MOTIF_ROWS

MAX_ACTIVE_ROWS = 64
QUANT_ACTIVATION = 255
QUANT_OUTPUT = 64
SCORE_DENOMINATOR = QUANT_ACTIVATION * QUANT_ACTIVATION * QUANT_OUTPUT * 256
DEFAULT_EVAL_SCALE_Q8 = 400 * 256

MAX_HIDDEN = 1024
MAX_OUTPUT_BUCKETS = 8
MAX_INPUT_ROWS = 4096
MAX_FEATURE_GROUPS = 64
MAX_HEADS = 32
MAX_CALIBRATION_POINTS = 1024
MAX_EVAL_SCALE_Q8 = 1_000_000
MAX_SCORE_CP = 28000

BUCKET_RULE_PIECE_COUNT = 1
DEFAULT_BUCKET_RULE = BUCKET_RULE_PIECE_COUNT

HEADER_BYTES = 64
FEATURE_GROUP_BYTES = 16
HEAD_BYTES = 24
CALIBRATION_POINT_BYTES = 8
CHECKSUM_BYTES = 4
MAX_HEAD_NAME = 16
MAX_FILE_BYTES = (
    HEADER_BYTES
    + CHECKSUM_BYTES
    + MAX_FEATURE_GROUPS * FEATURE_GROUP_BYTES
    + MAX_HEADS * HEAD_BYTES
    + MAX_CALIBRATION_POINTS * CALIBRATION_POINT_BYTES
    + ACTIVITY_INPUT_ROWS * MAX_HIDDEN * 2
    + MAX_HIDDEN * 2
    + MAX_HEADS * MAX_OUTPUT_BUCKETS * 2 * MAX_HIDDEN * 2
    + MAX_HEADS * MAX_OUTPUT_BUCKETS * 4
)

EXTRACTORS = [
    {"id": EXTRACTOR_PIECE_SQUARE, "name": "piece-square", "version": 1, "rows": 768},
    {"id": EXTRACTOR_PIECE_COUNT, "name": "piece-count", "version": 1, "rows": 132},
    {"id": EXTRACTOR_SIDE_TO_MOVE, "name": "side-to-move", "version": 1, "rows": 1},
    {"id": EXTRACTOR_ACTIVITY_MOTIFS, "name": "activity-motifs", "version": 1, "rows": 8},
]

BASE_FEATURE_GROUPS = [
    {
        "extractor_id": EXTRACTOR_PIECE_SQUARE,
        "extractor_version": 1,
        "row_offset": 0,
        "row_count": PIECE_SQUARE_ROWS,
    },
    {
        "extractor_id": EXTRACTOR_PIECE_COUNT,
        "extractor_version": 1,
        "row_offset": MATERIAL_OFFSET,
        "row_count": PIECE_COUNT_ROWS,
    },
    {
        "extractor_id": EXTRACTOR_SIDE_TO_MOVE,
        "extractor_version": 1,
        "row_offset": TEMPO_ROW,
        "row_count": SIDE_TO_MOVE_ROWS,
    },
]

ACTIVITY_FEATURE_GROUPS = BASE_FEATURE_GROUPS + [
    {
        "extractor_id": EXTRACTOR_ACTIVITY_MOTIFS,
        "extractor_version": 1,
        "row_offset": ACTIVITY_OFFSET,
        "row_count": ACTIVITY_MOTIF_ROWS,
    }
]

BUCKET_DIVISORS = {2: 16, 3: 11, 4: 8, 5: 7, 6: 6, 7: 5, 8: 4}


def feature_groups(with_activity: bool = False) -> list[dict]:
    groups = ACTIVITY_FEATURE_GROUPS if with_activity else BASE_FEATURE_GROUPS
    return [dict(group) for group in groups]


def schema_json() -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "magic_hex": MAGIC.hex(),
        "bucket_rule": BUCKET_RULE_PIECE_COUNT,
        "limits": {
            "header_bytes": HEADER_BYTES,
            "feature_group_bytes": FEATURE_GROUP_BYTES,
            "head_bytes": HEAD_BYTES,
            "calibration_point_bytes": CALIBRATION_POINT_BYTES,
            "checksum_bytes": CHECKSUM_BYTES,
            "max_head_name": MAX_HEAD_NAME,
            "max_active_rows": MAX_ACTIVE_ROWS,
            "max_hidden": MAX_HIDDEN,
            "max_output_buckets": MAX_OUTPUT_BUCKETS,
            "max_input_rows": MAX_INPUT_ROWS,
            "max_feature_groups": MAX_FEATURE_GROUPS,
            "max_heads": MAX_HEADS,
            "max_calibration_points": MAX_CALIBRATION_POINTS,
            "max_eval_scale_q8": MAX_EVAL_SCALE_Q8,
            "max_score_cp": MAX_SCORE_CP,
            "max_file_bytes": MAX_FILE_BYTES,
        },
        "quantization": {
            "activation": QUANT_ACTIVATION,
            "output": QUANT_OUTPUT,
            "score_denominator": SCORE_DENOMINATOR,
            "default_eval_scale_q8": DEFAULT_EVAL_SCALE_Q8,
        },
        "extractors": EXTRACTORS,
        "layouts": {
            "v1": {
                "input_rows": BASE_INPUT_ROWS,
                "feature_groups": feature_groups(False),
            },
            "v2": {
                "input_rows": ACTIVITY_INPUT_ROWS,
                "feature_groups": feature_groups(True),
            },
        },
        "bucket_divisors": {str(key): value for key, value in BUCKET_DIVISORS.items()},
    }
