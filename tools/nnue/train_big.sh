#!/usr/bin/env bash
# Generate a large self-play dataset and train a wider TROXNNUE v4 network.
# Data chunks and the final checkpoint are reused, so rerunning resumes.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${NNUE_PYTHON:-$HOME/.venvs/nnue/bin/python}"
BULLET="$ROOT/tools/nnue/bullet/target/release/arsenic-bullet"
DATAGEN="$ROOT/build/datagen/datagen"

OUT_DIR="$ROOT/build/nnue/big"
TOTAL_GAMES=160000
CHUNK_GAMES=20000
WORKERS=12
PLAY_DEPTH=4
LABEL_DEPTH=6
POSITIONS_PER_GAME=32
SEED=20261221
OPENINGS="$ROOT/tools/openings_random.txt"
HIDDEN=1024
FORMAT=v4
EPOCHS=4
BATCH_SIZE=16384
LR=0.001
FINAL_LR=0.00001
EVAL_SCALE=400
WDL=0.0
NET_ID=""
NICE_LEVEL=10
VAL=""

usage() {
  cat <<'EOF'
usage: tools/nnue/train_big.sh [options]

Generates HCE self-play data in chunks, converts and shuffles it for Bullet,
trains a network, exports a TROXNNUE file, and inspects it. Existing data
chunks, converted data, and a finished checkpoint are reused on rerun.

Options:
  --games N               total self-play games (default 160000, about 4.8M positions)
  --chunk-games N         games per resumable chunk (default 20000)
  --workers N             datagen worker threads (default 12)
  --depth N               play depth (default 4)
  --label-depth N         deep label search depth (default 6)
  --positions-per-game N  sampled positions per game (default 32)
  --seed N                base seed, incremented per chunk (default 20261221)
  --openings FILE         opening file (default tools/openings_random.txt)
  --hidden N              hidden layer size, up to 1024 (default 1024)
  --format v4|v5          network format (default v4)
  --epochs N              superbatches, one epoch each (default 4)
  --batch-size N          positions per batch (default 16384)
  --lr F                  initial learning rate (default 0.001)
  --final-lr F            final cosine learning rate (default 0.00001)
  --eval-scale F          Bullet eval scale (default 400)
  --wdl F                 constant WDL blend (default 0.0)
  --net-id NAME           run name (default big_v4_<hidden>)
  --out-dir DIR           output directory (default build/nnue/big)
  --val FILE              optional held-out text data for validate.py
  --nice N                nice level for generation and training (default 10)
  -h, --help              show this help

Example:
  nohup tools/nnue/train_big.sh > build/nnue/big.log 2>&1 &
  tail -f build/nnue/big/logs/train.log

Resume reuses chunks matching the same seed, chunk size, and game count.
EOF
}

require_value() {
  local flag="$1"
  if [[ $# -lt 2 || -z "${2:-}" ]]; then
    echo "error: $flag requires a value" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  arg="$1"
  shift
  case "$arg" in
    --games) require_value "$arg" "$@"; TOTAL_GAMES="$1"; shift ;;
    --chunk-games) require_value "$arg" "$@"; CHUNK_GAMES="$1"; shift ;;
    --workers) require_value "$arg" "$@"; WORKERS="$1"; shift ;;
    --depth) require_value "$arg" "$@"; PLAY_DEPTH="$1"; shift ;;
    --label-depth) require_value "$arg" "$@"; LABEL_DEPTH="$1"; shift ;;
    --positions-per-game) require_value "$arg" "$@"; POSITIONS_PER_GAME="$1"; shift ;;
    --seed) require_value "$arg" "$@"; SEED="$1"; shift ;;
    --openings) require_value "$arg" "$@"; OPENINGS="$1"; shift ;;
    --hidden) require_value "$arg" "$@"; HIDDEN="$1"; shift ;;
    --format) require_value "$arg" "$@"; FORMAT="$1"; shift ;;
    --epochs) require_value "$arg" "$@"; EPOCHS="$1"; shift ;;
    --batch-size) require_value "$arg" "$@"; BATCH_SIZE="$1"; shift ;;
    --lr) require_value "$arg" "$@"; LR="$1"; shift ;;
    --final-lr) require_value "$arg" "$@"; FINAL_LR="$1"; shift ;;
    --eval-scale) require_value "$arg" "$@"; EVAL_SCALE="$1"; shift ;;
    --wdl) require_value "$arg" "$@"; WDL="$1"; shift ;;
    --net-id) require_value "$arg" "$@"; NET_ID="$1"; shift ;;
    --out-dir) require_value "$arg" "$@"; OUT_DIR="$1"; shift ;;
    --val) require_value "$arg" "$@"; VAL="$1"; shift ;;
    --nice) require_value "$arg" "$@"; NICE_LEVEL="$1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

for value in TOTAL_GAMES CHUNK_GAMES WORKERS PLAY_DEPTH LABEL_DEPTH POSITIONS_PER_GAME HIDDEN EPOCHS BATCH_SIZE; do
  if ! [[ "${!value}" =~ ^[0-9]+$ ]] || (( ${!value} < 1 )); then
    echo "error: $value must be a positive integer" >&2
    exit 2
  fi
done
if ! [[ "$NICE_LEVEL" =~ ^[0-9]+$ ]]; then
  echo "error: NICE_LEVEL must be a non-negative integer" >&2
  exit 2
fi
if (( HIDDEN > 1024 )); then
  echo "error: --hidden is capped at 1024" >&2
  exit 2
fi
if [[ "$FORMAT" != "v4" && "$FORMAT" != "v5" ]]; then
  echo "error: --format must be v4 or v5" >&2
  exit 2
fi
if [[ ! -f "$OPENINGS" ]]; then
  echo "error: opening file not found: $OPENINGS" >&2
  exit 1
fi
if [[ -n "$VAL" && ! -f "$VAL" ]]; then
  echo "error: validation file not found: $VAL" >&2
  exit 1
fi
if [[ -z "$NET_ID" ]]; then
  NET_ID="big_${FORMAT}_${HIDDEN}"
fi

DATA_DIR="$OUT_DIR/data"
LOG_DIR="$OUT_DIR/logs"
mkdir -p "$DATA_DIR" "$LOG_DIR"
exec > >(tee "$LOG_DIR/train.log") 2>&1

echo "Building datagen (no-op if current)..."
(cd "$ROOT" && ./build.sh --release --native datagen >/dev/null)
if [[ ! -x "$BULLET" ]]; then
  echo "Building arsenic-bullet..."
  (cd "$ROOT/tools/nnue/bullet" && cargo build --release)
fi
if [[ ! -x "$PY" ]]; then
  echo "Creating NNUE Python environment at $HOME/.venvs/nnue..."
  python3 -m venv "$HOME/.venvs/nnue"
  "$HOME/.venvs/nnue/bin/pip" install -r "$ROOT/tools/nnue/requirements.txt"
  PY="$HOME/.venvs/nnue/bin/python"
fi
NICE_CMD=()
if (( NICE_LEVEL > 0 )); then
  NICE_CMD=(nice -n "$NICE_LEVEL")
fi

CHUNKS=$(( (TOTAL_GAMES + CHUNK_GAMES - 1) / CHUNK_GAMES ))
echo "Dataset: $TOTAL_GAMES games in $CHUNKS chunks ($CHUNK_GAMES max each), $WORKERS workers"
for (( index = 0; index < CHUNKS; ++index )); do
  remaining=$(( TOTAL_GAMES - index * CHUNK_GAMES ))
  games=$CHUNK_GAMES
  if (( games > remaining )); then
    games=$remaining
  fi
  chunk_seed=$(( SEED + index ))
  label="$(printf '%04d' "$index")"
  chunk="$DATA_DIR/chunk-${label}-seed-${chunk_seed}.txt"
  if [[ -s "$chunk" ]]; then
    echo "[$((index + 1))/$CHUNKS] reusing $chunk ($(wc -l < "$chunk") positions)"
    continue
  fi
  tmp="$chunk.tmp.$$"
  echo "[$((index + 1))/$CHUNKS] generating $games games, seed $chunk_seed"
  {
    "${NICE_CMD[@]}" "$DATAGEN" --out "$tmp" \
      --games "$games" --depth "$PLAY_DEPTH" --label-depth "$LABEL_DEPTH" \
      --label-interval 1 --positions-per-game "$POSITIONS_PER_GAME" \
      --workers "$WORKERS" --seed "$chunk_seed" --eval handcrafted \
      --openings "$OPENINGS"
  } > "$LOG_DIR/chunk-${label}.log" 2>&1
  if [[ ! -s "$tmp" ]]; then
    rm -f "$tmp"
    echo "error: chunk generation produced no positions; see $LOG_DIR/chunk-${label}.log" >&2
    exit 1
  fi
  mv "$tmp" "$chunk"
  echo "[$((index + 1))/$CHUNKS] wrote $(wc -l < "$chunk") positions to $chunk"
done

mapfile -t CHUNKS_DONE < <(find "$DATA_DIR" -maxdepth 1 -name 'chunk-*.txt' -print | sort)
if (( ${#CHUNKS_DONE[@]} == 0 )); then
  echo "error: no data chunks found in $DATA_DIR" >&2
  exit 1
fi

MERGED="$OUT_DIR/merged.txt"
if [[ ! -s "$MERGED" ]] || [[ -n "$(find "${CHUNKS_DONE[@]}" -newer "$MERGED" -print -quit)" ]]; then
  echo "Merging ${#CHUNKS_DONE[@]} chunks into $MERGED"
  tmp="$MERGED.tmp.$$"
  cat "${CHUNKS_DONE[@]}" > "$tmp"
  mv "$tmp" "$MERGED"
fi

BULLET_TEXT="$OUT_DIR/merged.bullet.txt"
if [[ ! -s "$BULLET_TEXT" || "$MERGED" -nt "$BULLET_TEXT" ]]; then
  echo "Converting text data for Bullet..."
  "$PY" "$ROOT/tools/nnue/bullet_data.py" "$MERGED" "$BULLET_TEXT"
fi

RAW_DATA="$OUT_DIR/merged.data"
if [[ ! -s "$RAW_DATA" || "$BULLET_TEXT" -nt "$RAW_DATA" ]]; then
  echo "Converting to BulletFormat..."
  "$BULLET" convert --input "$BULLET_TEXT" --output "$RAW_DATA"
fi

SHUF_DATA="$OUT_DIR/merged.shuf.data"
if [[ ! -s "$SHUF_DATA" || "$RAW_DATA" -nt "$SHUF_DATA" ]]; then
  echo "Shuffling BulletFormat data..."
  "$BULLET" shuffle --input "$RAW_DATA" --output "$SHUF_DATA" --seed 1
fi

POSITIONS=$(( $(wc -c < "$SHUF_DATA") / 32 ))
if (( POSITIONS < 1 )); then
  echo "error: shuffled dataset is empty" >&2
  exit 1
fi
BATCHES_PER_SUPERBATCH=$(( POSITIONS / BATCH_SIZE ))
if (( BATCHES_PER_SUPERBATCH < 1 )); then
  BATCHES_PER_SUPERBATCH=1
fi
TRAIN_POSITIONS=$(( BATCHES_PER_SUPERBATCH * BATCH_SIZE * EPOCHS ))

TRAINER_DIR="$OUT_DIR/bullet"
CKPT_DIR="$TRAINER_DIR/${NET_ID}-${EPOCHS}"
CKPT="$CKPT_DIR/quantised.bin"
if [[ -s "$CKPT" ]]; then
  echo "Reusing checkpoint $CKPT"
else
  echo "Training: hidden=$HIDDEN format=$FORMAT positions=$POSITIONS epochs=$EPOCHS total_training_positions=$TRAIN_POSITIONS"
  TRAIN_ARGS=(
    --data "$SHUF_DATA"
    --out-dir "$TRAINER_DIR"
    --net-id "$NET_ID"
    --format "$FORMAT"
    --hidden "$HIDDEN"
    --superbatches "$EPOCHS"
    --batch-size "$BATCH_SIZE"
    --batches-per-superbatch "$BATCHES_PER_SUPERBATCH"
    --lr "$LR"
    --final-lr "$FINAL_LR"
    --lr-schedule cosine
    --wdl "$WDL"
    --eval-scale "$EVAL_SCALE"
    --save-rate 1
  )
  if [[ "$FORMAT" == "v5" ]]; then
    TRAIN_ARGS+=(--king-buckets 8)
  fi
  "${NICE_CMD[@]}" "$BULLET" "${TRAIN_ARGS[@]}"
fi

if [[ ! -s "$CKPT" ]]; then
  echo "error: training did not produce $CKPT" >&2
  exit 1
fi

OUT_NET="$OUT_DIR/${NET_ID}.nnue"
EXPORT_ARGS=(--hidden "$HIDDEN" --buckets 8 --format "$FORMAT" --eval-scale "$EVAL_SCALE")
if [[ "$FORMAT" == "v5" ]]; then
  EXPORT_ARGS+=(--king-buckets 8)
fi
echo "Exporting $OUT_NET"
"$PY" "$ROOT/tools/nnue/bullet_export.py" "$CKPT" "$OUT_NET" "${EXPORT_ARGS[@]}"
"$PY" "$ROOT/tools/nnue/arsenic_nnue.py" inspect --net "$OUT_NET"

if [[ -n "$VAL" ]]; then
  echo "Validating on $VAL"
  "$PY" "$ROOT/tools/nnue/validate.py" --net "$OUT_NET" --data "$VAL" | tee "$LOG_DIR/validate.log"
fi

echo
echo "Done."
echo "Network: $OUT_NET"
echo "Dataset: $POSITIONS positions, $EPOCHS epochs, $TRAIN_POSITIONS training positions"
echo "Test it with:"
echo "  python3 tools/match.py --a build/arsenic/arsenic --b build/arsenic/arsenic \\"
echo "    --games 200 --a-depth 6 --b-depth 6 --openings tools/openings_random.txt \\"
echo "    --a-option \"EvalFile=$OUT_NET\" --b-option \"EvalFile=<embedded>\""
