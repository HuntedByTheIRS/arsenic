//! Train a TROXNNUE v4 or v5-compatible Bullet network on Arsenic data.
//!
//! Version 4 is `(768 -> hidden) x2 -> 1` with SCReLU and eight material
//! output buckets. Version 5 uses Bullet's `ChessBucketsMirrored` inputs with
//! configurable mirrored king buckets. The saved quantised format is
//! directly convertible with tools/nnue/bullet_export.py.

mod arsp;

use arsp::{ArspConfig, ArspDataLoader};
use bullet_lib::{
    game::{
        inputs::{Chess768, ChessBucketsMirrored, SparseInputType},
        outputs::MaterialCount,
    },
    nn::optimiser::{AdamW, AdamWParams},
    trainer::{
        save::SavedFormat,
        schedule::{
            TrainingSchedule, TrainingSteps,
            lr::{LrScheduler, StepLR},
            wdl::{self, WdlScheduler},
        },
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};
use bullet_trainer::reader::DataReader;
use bulletformat::{BulletFormat, ChessBoard};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const BUCKETS: usize = 8;
const QA: i16 = 255;
const QB: i16 = 64;
const MAX_HIDDEN: usize = 1024;
const KING_BUCKET_LAYOUT_SIZE: usize = 32;
const MAX_KING_BUCKETS: usize = 16;
const DEFAULT_MAX_EPOCHS: usize = 100;
const FAST_KERNEL_OUTPUT_WEIGHT_LIMIT: i16 = 127;
const OUTPUT_WEIGHT_APPROACH_THRESHOLD: i16 = 120;
const INPUTS: usize = 768;


#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Recipe {
    batches_per_superbatch: usize,
    positions_per_superbatch: u64,
    superbatches: usize,
    total_positions: u64,
}

fn round_div(numerator: u64, denominator: u64) -> u64 {
    (numerator + denominator / 2) / denominator
}

fn compute_recipe(
    dataset_positions: u64,
    target_positions: u64,
    batch_size: usize,
    max_epochs: usize,
) -> Result<Recipe, String> {
    if dataset_positions == 0 {
        return Err("dataset positions must be positive".to_string());
    }
    if target_positions == 0 {
        return Err("target positions must be positive".to_string());
    }
    if batch_size == 0 {
        return Err("batch size must be positive".to_string());
    }
    if max_epochs == 0 {
        return Err("max epochs must be positive".to_string());
    }
    let batch_size_u64 = batch_size as u64;
    let batches_u64 = round_div(dataset_positions, batch_size_u64).max(1);
    let batches_per_superbatch = usize::try_from(batches_u64)
        .map_err(|_| "computed batches per superbatch does not fit in usize".to_string())?;
    let positions_per_superbatch = batches_u64
        .checked_mul(batch_size_u64)
        .ok_or_else(|| "positions per superbatch overflowed".to_string())?;
    let superbatches_u64 = round_div(target_positions, positions_per_superbatch).max(1);
    if superbatches_u64 > max_epochs as u64 {
        return Err(format!(
            "target {target_positions} positions needs {superbatches_u64} superbatches of \
             {positions_per_superbatch} positions on a {dataset_positions}-position dataset, \
             above the {max_epochs} epoch ceiling; lower --target-positions or raise --max-epochs"
        ));
    }
    let total_positions = superbatches_u64
        .checked_mul(positions_per_superbatch)
        .ok_or_else(|| "total training positions overflowed".to_string())?;
    let passes = total_positions as f64 / dataset_positions as f64;
    if passes > max_epochs as f64 {
        return Err(format!(
            "target {target_positions} positions trains {passes:.2} passes over the \
             {dataset_positions}-position dataset, above the {max_epochs} epoch ceiling; \
             lower --target-positions or raise --max-epochs"
        ));
    }
    let superbatches = usize::try_from(superbatches_u64)
        .map_err(|_| "computed superbatches does not fit in usize".to_string())?;
    Ok(Recipe {
        batches_per_superbatch,
        positions_per_superbatch,
        superbatches,
        total_positions,
    })
}

fn describe_recipe(
    dataset_positions: u64,
    target_positions: u64,
    batch_size: usize,
    recipe: Recipe,
) -> String {
    format!(
        "training recipe: dataset={} positions target={} batch_size={} \
         batches_per_superbatch={} positions_per_superbatch={} superbatches={} \
         total_positions={} ({:.2} passes over the dataset)",
        dataset_positions,
        target_positions,
        batch_size,
        recipe.batches_per_superbatch,
        recipe.positions_per_superbatch,
        recipe.superbatches,
        recipe.total_positions,
        recipe.total_positions as f64 / dataset_positions as f64,
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct OutputWeightStats {
    max_abs: i32,
    near_limit: usize,
    at_limit: usize,
    above_limit: usize,
    total: usize,
}

fn output_weight_stats(
    quantised: &[u8],
    feature_buckets: usize,
    hidden: usize,
    buckets: usize,
) -> Result<OutputWeightStats, String> {
    let feature_weight_bytes = INPUTS
        .checked_mul(feature_buckets)
        .and_then(|value| value.checked_mul(hidden))
        .and_then(|value| value.checked_mul(2))
        .ok_or_else(|| "output weight offset overflowed".to_string())?;
    let bias_bytes = hidden
        .checked_mul(2)
        .ok_or_else(|| "output weight offset overflowed".to_string())?;
    let offset = feature_weight_bytes
        .checked_add(bias_bytes)
        .ok_or_else(|| "output weight offset overflowed".to_string())?;
    let count = buckets
        .checked_mul(2)
        .and_then(|value| value.checked_mul(hidden))
        .ok_or_else(|| "output weight count overflowed".to_string())?;
    let end = offset
        .checked_add(
            count
                .checked_mul(2)
                .ok_or_else(|| "output weight count overflowed".to_string())?,
        )
        .ok_or_else(|| "output weight count overflowed".to_string())?;
    if quantised.len() < end {
        return Err(format!(
            "quantised buffer has {} bytes, needs at least {end}",
            quantised.len()
        ));
    }
    let mut stats = OutputWeightStats {
        total: count,
        ..OutputWeightStats::default()
    };
    for index in 0..count {
        let pos = offset + index * 2;
        let value = i16::from_le_bytes([quantised[pos], quantised[pos + 1]]);
        let abs = i32::from(value).abs();
        stats.max_abs = stats.max_abs.max(abs);
        if abs >= i32::from(OUTPUT_WEIGHT_APPROACH_THRESHOLD) {
            stats.near_limit += 1;
        }
        if abs == i32::from(FAST_KERNEL_OUTPUT_WEIGHT_LIMIT) {
            stats.at_limit += 1;
        }
        if abs > i32::from(FAST_KERNEL_OUTPUT_WEIGHT_LIMIT) {
            stats.above_limit += 1;
        }
    }
    Ok(stats)
}

fn report_checkpoint_saturation(
    out_dir: &str,
    net_id: &str,
    feature_buckets: usize,
    hidden: usize,
    buckets: usize,
) {
    let root = Path::new(out_dir);
    let prefix = format!("{net_id}-");
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let mut checkpoints: Vec<(usize, std::path::PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(suffix) = name.strip_prefix(&prefix) else {
            continue;
        };
        let Ok(superbatch) = suffix.parse::<usize>() else {
            continue;
        };
        checkpoints.push((superbatch, entry.path()));
    }
    if checkpoints.is_empty() {
        return;
    }
    checkpoints.sort_by_key(|(superbatch, _)| *superbatch);
    let mut first_approaching: Option<(usize, OutputWeightStats)> = None;
    let mut first_reached: Option<(usize, OutputWeightStats)> = None;
    let mut first_exceeded: Option<(usize, OutputWeightStats)> = None;
    println!("output weight check (fast-kernel limit +-127):");
    for (superbatch, directory) in &checkpoints {
        let path = directory.join("quantised.bin");
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let stats = match output_weight_stats(&bytes, feature_buckets, hidden, buckets) {
            Ok(stats) => stats,
            Err(error) => {
                eprintln!("warning: cannot check {}: {error}", path.display());
                continue;
            }
        };
        println!(
            "  superbatch {superbatch}: max abs {} (near limit {}, at limit {}, above limit {})",
            stats.max_abs, stats.near_limit, stats.at_limit, stats.above_limit
        );
        if stats.near_limit > 0 && first_approaching.is_none() {
            first_approaching = Some((*superbatch, stats));
        }
        if stats.at_limit > 0 && first_reached.is_none() {
            first_reached = Some((*superbatch, stats));
        }
        if stats.above_limit > 0 && first_exceeded.is_none() {
            first_exceeded = Some((*superbatch, stats));
        }
    }
    if let Some((superbatch, stats)) = first_exceeded {
        eprintln!(
            "warning: checkpoint {net_id}-{superbatch} has {} output weight(s) above +-127 \
             (max abs {}); inference will use the wide dual kernel",
            stats.above_limit, stats.max_abs
        );
    }
    if let Some((superbatch, stats)) = first_reached {
        eprintln!(
            "warning: checkpoint {net_id}-{superbatch} reached the +-127 fast-kernel output \
             weight limit ({} weight(s) at the limit, max abs {}); further training will \
             exceed it and switch inference to the wide dual kernel",
            stats.at_limit, stats.max_abs
        );
    }
    if let Some((superbatch, stats)) = first_approaching {
        if first_reached.is_none() && first_exceeded.is_none() {
            eprintln!(
                "warning: checkpoint {net_id}-{superbatch} has {} output weight(s) at or \
                 above {OUTPUT_WEIGHT_APPROACH_THRESHOLD} (max abs {}), approaching the +-127 \
                 fast-kernel limit; consider fewer training positions",
                stats.near_limit, stats.max_abs
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FormatVersion {
    V4,
    V5,
}

impl FormatVersion {
    fn label(self) -> &'static str {
        match self {
            FormatVersion::V4 => "v4",
            FormatVersion::V5 => "v5",
        }
    }
}

fn uniform_king_bucket_layout(king_buckets: usize) -> [usize; KING_BUCKET_LAYOUT_SIZE] {
    let mut layout = [0usize; KING_BUCKET_LAYOUT_SIZE];
    for (index, slot) in layout.iter_mut().enumerate() {
        *slot = index * king_buckets / KING_BUCKET_LAYOUT_SIZE;
    }
    layout
}

#[derive(Clone, Debug)]
enum WdlSchedule {
    Constant(wdl::ConstantWDL),
    Linear(wdl::LinearWDL),
}

impl WdlScheduler for WdlSchedule {
    fn blend(&self, batch: usize, superbatch: usize, max: usize) -> f32 {
        match self {
            WdlSchedule::Constant(schedule) => schedule.blend(batch, superbatch, max),
            WdlSchedule::Linear(schedule) => schedule.blend(batch, superbatch, max),
        }
    }

    fn colourful(&self) -> String {
        match self {
            WdlSchedule::Constant(schedule) => schedule.colourful(),
            WdlSchedule::Linear(schedule) => schedule.colourful(),
        }
    }
}

struct Config {
    files: Vec<String>,
    arsp: Option<String>,
    arsp_threads: Option<usize>,
    arsp_prefetch: usize,
    arsp_shuffle: usize,
    arsp_chunk: usize,
    arsp_seed: u64,
    out_dir: String,
    net_id: String,
    format: FormatVersion,
    king_buckets: Option<usize>,
    king_bucket_layout: Option<[usize; KING_BUCKET_LAYOUT_SIZE]>,
    init_weights: Option<String>,
    hidden: usize,
    superbatches: usize,
    batch_size: usize,
    batches_per_superbatch: usize,
    target_positions: Option<u64>,
    max_epochs: usize,
    max_epochs_explicit: bool,
    superbatches_explicit: bool,
    batches_per_superbatch_explicit: bool,
    lr: f32,
    final_lr: f32,
    lr_schedule: LrScheduleKind,
    lr_gamma: f32,
    lr_step: Option<usize>,
    // Passing --wdl alone keeps a constant blend; --wdl with --wdl-end
    // gives a linear taper for datasets with real game outcomes.
    wdl: Option<f32>,
    wdl_end: Option<f32>,
    threads: usize,
    batch_queue_size: usize,
    eval_scale: f32,
    save_rate: usize,
    seed: u64,
    mirror_augment: bool,
    score_clip: Option<i16>,
    init_scale: f32,
    weight_decay: f32,
    beta1: f32,
    beta2: f32,
    min_weight: f32,
    max_weight: f32,
    loss_power: f32,
    buckets: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LrScheduleKind {
    Cosine,
    Step,
}

#[derive(Clone, Debug)]
enum LrSchedule {
    Cosine(BatchCosineLR),
    Step(StepLR),
}

// Cosine decay over every batch in the run. Bullet's CosineDecayLR only
// changes the rate between superbatches, so --superbatches 1 trained the
// whole run at the final learning rate.
#[derive(Clone, Debug)]
struct BatchCosineLR {
    initial_lr: f32,
    final_lr: f32,
    batches_per_superbatch: usize,
    total_batches: usize,
}

impl LrScheduler for BatchCosineLR {
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        if self.total_batches <= 1 {
            return self.initial_lr;
        }
        let step = superbatch.saturating_sub(1) * self.batches_per_superbatch + batch;
        let progress =
            (step as f32 / (self.total_batches - 1) as f32).clamp(0.0, 1.0);
        let lambda = 0.5 * (1.0 - (std::f32::consts::PI * progress).cos());
        self.initial_lr + lambda * (self.final_lr - self.initial_lr)
    }

    fn colourful(&self) -> String {
        format!(
            "start at {} and cosine decay to {} over {} batches",
            self.initial_lr,
            self.final_lr,
            self.total_batches,
        )
    }
}

impl LrScheduler for LrSchedule {
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        match self {
            LrSchedule::Cosine(schedule) => schedule.lr(batch, superbatch),
            LrSchedule::Step(schedule) => schedule.lr(batch, superbatch),
        }
    }

    fn colourful(&self) -> String {
        match self {
            LrSchedule::Cosine(schedule) => schedule.colourful(),
            LrSchedule::Step(schedule) => schedule.colourful(),
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            files: Vec::new(),
            arsp: None,
            arsp_threads: None,
            arsp_prefetch: arsp::DEFAULT_PREFETCH_FRAMES,
            arsp_shuffle: arsp::DEFAULT_SHUFFLE_POSITIONS,
            arsp_chunk: arsp::DEFAULT_CHUNK_POSITIONS,
            arsp_seed: arsp::DEFAULT_SHUFFLE_SEED,
            out_dir: "checkpoints".to_string(),
            net_id: "arsenic-v4".to_string(),
            format: FormatVersion::V4,
            king_buckets: None,
            king_bucket_layout: None,
            init_weights: None,
            hidden: 512,
            superbatches: 100,
            batch_size: 16_384,
            batches_per_superbatch: 1000,
            target_positions: None,
            max_epochs: DEFAULT_MAX_EPOCHS,
            max_epochs_explicit: false,
            superbatches_explicit: false,
            batches_per_superbatch_explicit: false,
            lr: 0.001,
            final_lr: 0.00001,
            lr_schedule: LrScheduleKind::Cosine,
            lr_gamma: 0.3,
            lr_step: None,
            wdl: None,
            wdl_end: None,
            threads: 4,
            batch_queue_size: 64,
            eval_scale: 271.5856,
            save_rate: 10,
            seed: 198_273_612,
            mirror_augment: true,
            score_clip: Some(2000),
            init_scale: 0.5,
            weight_decay: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            min_weight: -1.98,
            max_weight: 1.98,
            loss_power: 1.0,
            buckets: BUCKETS,
        }
    }
}

fn usage() -> ! {
    eprintln!(
        r#"usage: arsenic-bullet convert --input FILE --output FILE
              arsenic-bullet shuffle --input FILE --output FILE [--seed N]
              arsenic-bullet arsp-export --input DIR --output FILE [--limit N]
              arsenic-bullet --arsp DIR [options]
              arsenic-bullet --data FILE [--data FILE ...] [options]

convert reads `<FEN> | <score> | <result>` text lines and writes BulletFormat .data
shuffle randomly reorders the 32-byte records of a BulletFormat .data file
arsp-export decodes an ARSP dataset once and writes BulletFormat ChessBoard records

options:
  --arsp DIR          ARSP dataset directory; frames decode asynchronously in
                      workers, prefetch through bounded queues, and pass through
                      a bounded shuffle buffer before training
  --arsp-threads N    ARSP frame decode workers (default: --threads)
  --arsp-prefetch N   queued frame jobs and decoded frames (default: 32)
  --arsp-shuffle N    shuffle buffer capacity in positions (default: 1000000)
  --arsp-chunk N      positions per emitted chunk (default: 65536)
  --arsp-seed N       shuffle seed (default: 20261222)
  --out-dir DIR       checkpoint root (default: checkpoints)
  --net-id NAME       run name (default: arsenic-v4)
  --format v4|v5      TROXNNUE format version (default: v4)
  --king-buckets N    v5 mirrored king buckets (default: 8 with --format v5)
  --king-bucket-layout SPEC  v5 comma-separated 32-entry king bucket layout
  --init-weights FILE  initial float weights file (weights.bin format)
  --hidden N          hidden size (default: 512, max: 1024)
  --superbatches N    training length (default: 100)
  --batch-size N      positions per batch (default: 16384)
  --batches-per-superbatch N  batches per superbatch (default: 1000)
  --target-positions N  target total training positions for --arsp; computes
                      --superbatches and --batches-per-superbatch
  --max-epochs N      ceiling for --target-positions (default: 100)
  --lr F              initial learning rate (default: 0.001)
  --final-lr F        final learning rate for cosine decay (default: 0.00001)
  --lr-schedule M     cosine|step (default: cosine)
  --lr-gamma F        step decay factor (default: 0.3)
  --lr-step N         step length in superbatches (default: superbatches / 3)
  --wdl F             constant WDL blend (default: 0.0)
  --wdl-end F         optional end for a linear taper; requires --wdl START
  --threads N         mapper threads and default ARSP decode workers (default: 4)
  --batch-queue N     queued batches (default: 64)
  --eval-scale F      Bullet eval scale (default: 271.5856)
  --save-rate N       save every N superbatches (default: 10)
  --seed N            weight initialisation seed (default: 198273612)
  --mirror-augment    randomly mirror half the input positions (default: on)
  --no-mirror-augment disable mirror augmentation
  --score-clip N      clamp absolute training scores to N centipawns (default:
                      2000, 0 disables)
  --init-scale F      multiply Kaiming initial weight stdev by F (default: 0.5)
  --weight-decay F    AdamW weight decay (default: 0.01)
  --beta1 F           AdamW beta1 (default: 0.9)
  --beta2 F           AdamW beta2 (default: 0.999)
  --min-weight F      AdamW weight clip lower bound (default: -1.98)
  --max-weight F      AdamW weight clip upper bound (default: 1.98)
  --loss-power F      loss exponent on |sigmoid(output) - target| (default: 1)
  --buckets N         output material buckets in 2..=8 (default: 8)

--data files are legacy BulletFormat .data files; prefer --arsp for compressed
ARSP datasets. Convert text data with the convert subcommand."#
    );
    std::process::exit(2);
}

fn convert_text(input: &str, output: &str) -> Result<(), String> {
    let source = std::fs::File::open(input).map_err(|error| format!("{input}: {error}"))?;
    let output_file =
        std::fs::File::create(output).map_err(|error| format!("{output}: {error}"))?;
    let reader = BufReader::new(source);
    let mut writer = BufWriter::new(output_file);
    let mut data = Vec::new();
    let mut parsed = 0usize;
    let mut errors = 0usize;
    for (line_number, line) in reader.lines().enumerate() {
        let line = line.map_err(|error| format!("{input}: {error}"))?;
        let text = line.trim();
        if text.is_empty() || text.starts_with('#') {
            continue;
        }
        match text.parse::<ChessBoard>() {
            Ok(board) => {
                data.push(board);
                parsed += 1;
                if data.len() >= 16_384 {
                    ChessBoard::write_to_bin(&mut writer, &data)
                        .map_err(|error| format!("{output}: {error}"))?;
                    data.clear();
                }
            }
            Err(message) => {
                errors += 1;
                if errors <= 20 {
                    eprintln!("{input}:{}: {message}", line_number + 1);
                }
            }
        }
    }
    if !data.is_empty() {
        ChessBoard::write_to_bin(&mut writer, &data)
            .map_err(|error| format!("{output}: {error}"))?;
    }
    writer
        .flush()
        .map_err(|error| format!("{output}: {error}"))?;
    if errors > 0 {
        return Err(format!("{errors} text lines could not be parsed"));
    }
    println!("wrote {parsed} positions to {output}");
    Ok(())
}

fn shuffle_records(data: &mut [u8], seed: u64) {
    let record = std::mem::size_of::<ChessBoard>();
    assert_eq!(data.len() % record, 0);
    let count = data.len() / record;
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for index in (1..count).rev() {
        let other = (next() % (index as u64 + 1)) as usize;
        for byte in 0..record {
            data.swap(index * record + byte, other * record + byte);
        }
    }
}

fn shuffle_cli(args: &[String]) -> ! {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut seed = 20261221u64;
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        let mut next = |flag: &str| -> String {
            index += 1;
            if index >= args.len() {
                eprintln!("missing value for {flag}");
                usage();
            }
            args[index].clone()
        };
        match flag {
            "--input" | "-i" => input = Some(next(flag)),
            "--output" | "-o" => output = Some(next(flag)),
            "--seed" => {
                let value = next(flag);
                seed = value
                    .parse()
                    .unwrap_or_else(|_| panic!("invalid --seed: {value}"));
            }
            "-h" | "--help" => usage(),
            other => {
                eprintln!("unknown shuffle option: {other}");
                usage();
            }
        }
        index += 1;
    }
    let (Some(input), Some(output)) = (input, output) else {
        eprintln!("shuffle requires --input and --output");
        usage();
    };
    if input == output {
        eprintln!("shuffle input and output must differ");
        std::process::exit(1);
    }
    let metadata = std::fs::metadata(&input)
        .unwrap_or_else(|error| panic!("cannot read {input}: {error}"));
    let bytes = metadata.len();
    if bytes % std::mem::size_of::<ChessBoard>() as u64 != 0 {
        eprintln!("{input}: size {bytes} is not a multiple of the 32-byte record");
        std::process::exit(1);
    }
    const MAX_SHUFFLE_BYTES: u64 = 4_000_000_000;
    if bytes > MAX_SHUFFLE_BYTES {
        eprintln!(
            "{input}: {bytes} bytes exceeds the 4 GB in-memory shuffle limit; split first"
        );
        std::process::exit(1);
    }
    let mut data = std::fs::read(&input)
        .unwrap_or_else(|error| panic!("cannot read {input}: {error}"));
    shuffle_records(&mut data, seed);
    std::fs::write(&output, &data)
        .unwrap_or_else(|error| panic!("cannot write {output}: {error}"));
    println!(
        "shuffled {} positions to {output} (seed {seed})",
        data.len() / std::mem::size_of::<ChessBoard>()
    );
    std::process::exit(0);
}

fn convert_cli(args: &[String]) -> ! {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        let mut next = |flag: &str| -> String {
            index += 1;
            if index >= args.len() {
                eprintln!("missing value for {flag}");
                usage();
            }
            args[index].clone()
        };
        match flag {
            "--input" | "-i" => input = Some(next(flag)),
            "--output" | "-o" => output = Some(next(flag)),
            "-h" | "--help" => usage(),
            other => {
                eprintln!("unknown convert option: {other}");
                usage();
            }
        }
        index += 1;
    }
    let (Some(input), Some(output)) = (input, output) else {
        eprintln!("convert requires --input and --output");
        usage();
    };
    match convert_text(&input, &output) {
        Ok(()) => std::process::exit(0),
        Err(error) => {
            eprintln!("convert failed: {error}");
            std::process::exit(1);
        }
    }
}

fn arsp_export_cli(args: &[String]) -> ! {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut limit: Option<usize> = None;
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        let mut next = |flag: &str| -> String {
            index += 1;
            if index >= args.len() {
                eprintln!("missing value for {flag}");
                usage();
            }
            args[index].clone()
        };
        match flag {
            "--input" | "-i" => input = Some(next(flag)),
            "--output" | "-o" => output = Some(next(flag)),
            "--limit" => limit = Some(parse_usize(&next(flag), flag)),
            "-h" | "--help" => usage(),
            other => {
                eprintln!("unknown arsp-export option: {other}");
                usage();
            }
        }
        index += 1;
    }
    let (Some(input), Some(output)) = (input, output) else {
        eprintln!("arsp-export requires --input and --output");
        usage();
    };
    let loader = ArspDataLoader::new(Path::new(&input), ArspConfig::default())
        .unwrap_or_else(|error| {
            eprintln!("error: {error}");
            std::process::exit(1);
        });
    match loader.export_once(Path::new(&output), limit) {
        Ok(written) => {
            println!("wrote {written} BulletFormat records to {output}");
            std::process::exit(0);
        }
        Err(error) => {
            eprintln!("arsp-export failed: {error}");
            std::process::exit(1);
        }
    }
}

fn parse_usize(value: &str, flag: &str) -> usize {
    value
        .parse()
        .unwrap_or_else(|_| panic!("invalid integer for {flag}: {value}"))
}

fn parse_f32(value: &str, flag: &str) -> f32 {
    value
        .parse()
        .unwrap_or_else(|_| panic!("invalid number for {flag}: {value}"))
}

fn parse_args() -> Config {
    let mut cfg = Config::default();
    let args: Vec<String> = std::env::args().collect();
    let mut index = 1;
    while index < args.len() {
        let flag = args[index].as_str();
        let mut next = |flag: &str| -> String {
            index += 1;
            if index >= args.len() {
                eprintln!("missing value for {flag}");
                usage();
            }
            args[index].clone()
        };
        match flag {
            "--data" => cfg.files.push(next(flag)),
            "--arsp" => {
                if cfg.arsp.is_some() {
                    panic!("only one --arsp dataset may be passed");
                }
                cfg.arsp = Some(next(flag));
            }
            "--arsp-threads" => {
                cfg.arsp_threads = Some(parse_usize(&next(flag), flag));
            }
            "--arsp-prefetch" => {
                cfg.arsp_prefetch = parse_usize(&next(flag), flag);
            }
            "--arsp-shuffle" => {
                cfg.arsp_shuffle = parse_usize(&next(flag), flag);
            }
            "--arsp-chunk" => {
                cfg.arsp_chunk = parse_usize(&next(flag), flag);
            }
            "--arsp-seed" => {
                cfg.arsp_seed = next(flag)
                    .parse()
                    .unwrap_or_else(|_| panic!("invalid --arsp-seed value"));
            }
            "--out-dir" => cfg.out_dir = next(flag),
            "--net-id" => cfg.net_id = next(flag),
            "--format" => {
                cfg.format = match next(flag).as_str() {
                    "v4" => FormatVersion::V4,
                    "v5" => FormatVersion::V5,
                    other => panic!("invalid --format: {other} (expected v4 or v5)"),
                };
            }
            "--king-buckets" => {
                cfg.king_buckets = Some(parse_usize(&next(flag), flag));
            }
            "--king-bucket-layout" => {
                let spec = next(flag);
                let entries = spec.split(',').collect::<Vec<_>>();
                if entries.len() != KING_BUCKET_LAYOUT_SIZE {
                    panic!(
                        "--king-bucket-layout needs {KING_BUCKET_LAYOUT_SIZE} entries, got {}",
                        entries.len()
                    );
                }
                let mut layout = [0usize; KING_BUCKET_LAYOUT_SIZE];
                for (slot, entry) in layout.iter_mut().zip(entries) {
                    *slot = entry
                        .trim()
                        .parse()
                        .unwrap_or_else(|_| panic!("invalid --king-bucket-layout entry"));
                }
                cfg.king_bucket_layout = Some(layout);
            }
            "--init-weights" => cfg.init_weights = Some(next(flag)),
            "--hidden" => cfg.hidden = parse_usize(&next(flag), flag),
            "--superbatches" => {
                cfg.superbatches = parse_usize(&next(flag), flag);
                cfg.superbatches_explicit = true;
            }
            "--batch-size" => cfg.batch_size = parse_usize(&next(flag), flag),
            "--batches-per-superbatch" => {
                cfg.batches_per_superbatch = parse_usize(&next(flag), flag);
                cfg.batches_per_superbatch_explicit = true;
            }
            "--target-positions" => {
                let value = next(flag);
                cfg.target_positions = Some(
                    value
                        .parse::<u64>()
                        .unwrap_or_else(|_| panic!("invalid --target-positions: {value}")),
                );
            }
            "--max-epochs" => {
                cfg.max_epochs = parse_usize(&next(flag), flag);
                cfg.max_epochs_explicit = true;
            }
            "--lr" => cfg.lr = parse_f32(&next(flag), flag),
            "--final-lr" => cfg.final_lr = parse_f32(&next(flag), flag),
            "--lr-schedule" => {
                cfg.lr_schedule = match next(flag).as_str() {
                    "cosine" => LrScheduleKind::Cosine,
                    "step" => LrScheduleKind::Step,
                    other => {
                        panic!("invalid --lr-schedule: {other} (expected cosine or step)")
                    }
                };
            }
            "--lr-gamma" => cfg.lr_gamma = parse_f32(&next(flag), flag),
            "--lr-step" => cfg.lr_step = Some(parse_usize(&next(flag), flag)),
            "--wdl" => cfg.wdl = Some(parse_f32(&next(flag), flag)),
            "--wdl-end" => cfg.wdl_end = Some(parse_f32(&next(flag), flag)),
            "--threads" => cfg.threads = parse_usize(&next(flag), flag),
            "--batch-queue" => cfg.batch_queue_size = parse_usize(&next(flag), flag),
            "--eval-scale" => cfg.eval_scale = parse_f32(&next(flag), flag),
            "--save-rate" => cfg.save_rate = parse_usize(&next(flag), flag),
            "--seed" => {
                cfg.seed = next(flag)
                    .parse()
                    .unwrap_or_else(|_| panic!("invalid --seed value"));
            }
            "--mirror-augment" => cfg.mirror_augment = true,
            "--no-mirror-augment" => cfg.mirror_augment = false,
            "--score-clip" => {
                let value = next(flag);
                let parsed = value
                    .parse::<i16>()
                    .unwrap_or_else(|_| panic!("invalid --score-clip: {value}"));
                if parsed < 0 {
                    panic!("--score-clip must not be negative");
                }
                cfg.score_clip = (parsed > 0).then_some(parsed);
            }
            "--init-scale" => cfg.init_scale = parse_f32(&next(flag), flag),
            "--weight-decay" => cfg.weight_decay = parse_f32(&next(flag), flag),
            "--beta1" => cfg.beta1 = parse_f32(&next(flag), flag),
            "--beta2" => cfg.beta2 = parse_f32(&next(flag), flag),
            "--min-weight" => cfg.min_weight = parse_f32(&next(flag), flag),
            "--max-weight" => cfg.max_weight = parse_f32(&next(flag), flag),
            "--loss-power" => cfg.loss_power = parse_f32(&next(flag), flag),
            "--buckets" => cfg.buckets = parse_usize(&next(flag), flag),
            "-h" | "--help" => usage(),
            other => {
                eprintln!("unknown option: {other}");
                usage();
            }
        }
        index += 1;
    }
    if cfg.files.is_empty() && cfg.arsp.is_none() {
        eprintln!("at least one --arsp dataset or --data file is required");
        usage();
    }
    if cfg.arsp.is_some() && !cfg.files.is_empty() {
        panic!("--arsp cannot be combined with --data");
    }
    if cfg.arsp_prefetch == 0 {
        panic!("--arsp-prefetch must be positive");
    }
    if cfg.arsp_shuffle == 0 {
        panic!("--arsp-shuffle must be positive");
    }
    if cfg.arsp_chunk == 0 {
        panic!("--arsp-chunk must be positive");
    }
    if cfg.arsp_threads == Some(0) {
        panic!("--arsp-threads must be positive");
    }
    if cfg.hidden == 0 || cfg.hidden > MAX_HIDDEN {
        panic!("--hidden must be in 1..={MAX_HIDDEN}");
    }
    if cfg.batch_size == 0 {
        panic!("--batch-size must be positive");
    }
    if cfg.superbatches == 0 {
        panic!("--superbatches must be positive");
    }
    if cfg.batches_per_superbatch == 0 {
        panic!("--batches-per-superbatch must be positive");
    }
    if let Some(target) = cfg.target_positions {
        if target == 0 {
            panic!("--target-positions must be positive");
        }
        if cfg.arsp.is_none() {
            panic!("--target-positions requires --arsp");
        }
        if cfg.superbatches_explicit || cfg.batches_per_superbatch_explicit {
            panic!(
                "--target-positions computes --superbatches and --batches-per-superbatch; \
                 do not pass them together"
            );
        }
        if cfg.max_epochs == 0 {
            panic!("--max-epochs must be positive");
        }
    } else if cfg.max_epochs_explicit {
        panic!("--max-epochs requires --target-positions");
    }
    if cfg.lr_step == Some(0) {
        panic!("--lr-step must be positive");
    }
    if !cfg.init_scale.is_finite() || cfg.init_scale <= 0.0 {
        panic!("--init-scale must be a positive finite number");
    }
    if cfg.min_weight > cfg.max_weight {
        panic!("--min-weight must not exceed --max-weight");
    }
    if !(0.0..=1.0).contains(&cfg.beta1) || !(0.0..1.0).contains(&cfg.beta2) {
        panic!("--beta1 must be in [0, 1] and --beta2 in [0, 1)");
    }
    if cfg.loss_power <= 0.0 {
        panic!("--loss-power must be positive");
    }
    if !(2..=8).contains(&cfg.buckets) {
        panic!("--buckets must be in 2..=8");
    }
    match cfg.format {
        FormatVersion::V4 => {
            if cfg.king_buckets.is_some() || cfg.king_bucket_layout.is_some() {
                panic!("--king-buckets and --king-bucket-layout require --format v5");
            }
        }
        FormatVersion::V5 => {
            let king_buckets = cfg.king_buckets.unwrap_or(8);
            if king_buckets == 0 || king_buckets > MAX_KING_BUCKETS {
                panic!("--king-buckets must be in 1..={MAX_KING_BUCKETS}");
            }
            if let Some(layout) = cfg.king_bucket_layout {
                let mut used = [false; MAX_KING_BUCKETS];
                for bucket in layout {
                    if bucket >= king_buckets {
                        panic!("--king-bucket-layout entries must be below --king-buckets");
                    }
                    used[bucket] = true;
                }
                if used[..king_buckets].iter().any(|used| !used) {
                    panic!("--king-bucket-layout must use every king bucket");
                }
            }
        }
    }
    cfg
}

fn run_trainer<I, const B: usize>(cfg: &Config, input: I)
where
    I: SparseInputType<RequiredDataType = ChessBoard>,
{
    let hidden_size = cfg.hidden;
    let input_size = input.num_inputs();
    let feature_buckets = match cfg.format {
        FormatVersion::V4 => 1,
        FormatVersion::V5 => cfg.king_buckets.unwrap_or(8),
    };
    println!(
        "training {} network: format={} inputs={} hidden={} output_buckets={}",
        cfg.net_id,
        cfg.format.label(),
        input_size,
        hidden_size,
        B
    );
    let arsp_loader = cfg.arsp.as_ref().map(|dataset| {
        ArspDataLoader::new(
            Path::new(dataset),
            ArspConfig {
                threads: cfg.arsp_threads.unwrap_or(cfg.threads.max(1)),
                prefetch_frames: cfg.arsp_prefetch,
                shuffle_positions: cfg.arsp_shuffle,
                chunk_positions: cfg.arsp_chunk,
                seed: cfg.arsp_seed,
            },
        )
        .unwrap_or_else(|error| {
            eprintln!("error: {error}");
            std::process::exit(1);
        })
    });
    let (superbatches, batches_per_superbatch) =
        if let (Some(loader), Some(target)) = (&arsp_loader, cfg.target_positions) {
            let dataset_positions = loader.positions();
            let recipe = compute_recipe(
                dataset_positions,
                target,
                cfg.batch_size,
                cfg.max_epochs,
            )
            .unwrap_or_else(|error| {
                eprintln!("error: {error}");
                std::process::exit(1);
            });
            println!(
                "{}",
                describe_recipe(dataset_positions, target, cfg.batch_size, recipe)
            );
            (recipe.superbatches, recipe.batches_per_superbatch)
        } else {
            (cfg.superbatches, cfg.batches_per_superbatch)
        };
    if let Some(loader) = &arsp_loader {
        println!("{}", loader.summary());
    }
    if cfg.lr_schedule == LrScheduleKind::Step {
        let step = cfg.lr_step.unwrap_or((superbatches / 3).max(1));
        if step == 0 {
            panic!("--lr-step must be positive");
        }
        let reached = superbatches.saturating_sub(1) / step;
        let intended = superbatches / step;
        if reached < intended {
            panic!(
                "--lr-schedule step with step {step} over {} superbatches reaches {} drops, not the intended {}; pass --lr-step at most {} so the last drop applies",
                superbatches,
                reached,
                intended,
                superbatches.saturating_sub(1) / intended.max(1)
            );
        }
    }
    let init_scale = cfg.init_scale;
    let loss_power = cfg.loss_power;
    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(input)
        .output_buckets(MaterialCount::<B>)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w")
                .round()
                .quantise::<i16>(QB)
                .transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .seed(cfg.seed)
        .build_custom(move |builder, (stm_inputs, ntm_inputs, output_buckets), targets| {
            let l0 = builder.new_affine("l0", input_size, hidden_size);
            let l1 = builder.new_affine("l1", 2 * hidden_size, B);
            if (init_scale - 1.0).abs() > f32::EPSILON {
                l0.init_with_effective_input_size(scaled_init_size(input_size, init_scale));
                l1.init_with_effective_input_size(scaled_init_size(
                    2 * hidden_size,
                    init_scale,
                ));
            }

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            let output = l1.forward(hidden_layer).select(output_buckets);
            let predicted = output.sigmoid();
            let loss = if loss_power == 2.0 {
                predicted.squared_error(targets)
            } else {
                predicted.power_error(targets, loss_power)
            };
            (output, loss)
        });
    if let Some(path) = &cfg.init_weights {
        if let Err(error) = trainer.optimiser.load_weights_from_file(path) {
            eprintln!("error: failed to initialise weights from {path}: {error:?}");
            std::process::exit(1);
        }
        println!("initialised weights from {path}");
    }
    trainer.optimiser.set_params(AdamWParams {
        decay: cfg.weight_decay,
        beta1: cfg.beta1,
        beta2: cfg.beta2,
        min_weight: cfg.min_weight,
        max_weight: cfg.max_weight,
    });

    let wdl_schedule = match (cfg.wdl, cfg.wdl_end) {
        (None, None) => WdlSchedule::Constant(wdl::ConstantWDL { value: 0.0 }),
        (Some(value), None) => WdlSchedule::Constant(wdl::ConstantWDL { value }),
        (Some(start), Some(end)) => WdlSchedule::Linear(wdl::LinearWDL { start, end }),
        (None, Some(_)) => panic!("--wdl-end requires --wdl START"),
    };
    let lr_scheduler = match cfg.lr_schedule {
        LrScheduleKind::Cosine => LrSchedule::Cosine(BatchCosineLR {
            initial_lr: cfg.lr,
            final_lr: cfg.final_lr,
            batches_per_superbatch,
            total_batches: superbatches.saturating_mul(batches_per_superbatch),
        }),
        LrScheduleKind::Step => {
            let step = cfg.lr_step.unwrap_or((superbatches / 3).max(1));
            println!(
                "step learning rate: start={} gamma={} step={} superbatches (lowest rate from superbatch {})",
                cfg.lr,
                cfg.lr_gamma,
                step,
                step * 3 + 1
            );
            LrSchedule::Step(StepLR {
                start: cfg.lr,
                gamma: cfg.lr_gamma,
                step,
            })
        }
    };
    let schedule = TrainingSchedule {
        net_id: cfg.net_id.clone(),
        eval_scale: cfg.eval_scale,
        steps: TrainingSteps {
            batch_size: cfg.batch_size,
            batches_per_superbatch,
            start_superbatch: 1,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl_schedule,
        lr_scheduler,
        save_rate: cfg.save_rate,
    };
    let settings = LocalSettings {
        threads: cfg.threads,
        test_set: None,
        output_directory: &cfg.out_dir,
        batch_queue_size: cfg.batch_queue_size,
    };
    if let Some(loader) = &arsp_loader {
        if cfg.mirror_augment || cfg.score_clip.is_some() {
            let reader = TransformReader::new(
                loader.clone(),
                cfg.seed,
                cfg.mirror_augment,
                cfg.score_clip,
            );
            trainer.run(&schedule, &settings, &reader);
        } else {
            trainer.run(&schedule, &settings, loader);
        }
    } else {
        let file_refs: Vec<&str> = cfg.files.iter().map(String::as_str).collect();
        let dataloader = DirectSequentialDataLoader::new(&file_refs);
        if cfg.mirror_augment || cfg.score_clip.is_some() {
            let reader = TransformReader::new(
                dataloader,
                cfg.seed,
                cfg.mirror_augment,
                cfg.score_clip,
            );
            trainer.run(&schedule, &settings, &reader);
        } else {
            trainer.run(&schedule, &settings, &dataloader);
        }
    }
    report_checkpoint_saturation(&cfg.out_dir, &cfg.net_id, feature_buckets, hidden_size, B);
}

// Mirrors and clips positions on the fly so augmented or filtered training
// sees the same on-disk BulletFormat files.
#[derive(Clone)]
struct TransformReader<R> {
    inner: R,
    seed: u64,
    mirror: bool,
    score_clip: Option<i16>,
}

impl<R> TransformReader<R> {
    fn new(inner: R, seed: u64, mirror: bool, score_clip: Option<i16>) -> Self {
        Self {
            inner,
            seed,
            mirror,
            score_clip,
        }
    }
}

impl<R: DataReader<ChessBoard>> DataReader<ChessBoard> for TransformReader<R> {
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, skip_count: usize, mut f: F) {
        let seed = self.seed ^ 0x6A09_E667_F3BC_C909;
        let mirror = self.mirror;
        let score_clip = self.score_clip;
        let mut base = skip_count as u64;
        self.inner.read_chunks(skip_count, |chunk| {
            let mut transformed = Vec::with_capacity(chunk.len());
            for (index, board) in chunk.iter().enumerate() {
                let mut board = *board;
                if let Some(limit) = score_clip {
                    board.score = board.score.clamp(-limit, limit);
                }
                if mirror {
                    let counter = base.wrapping_add(index as u64);
                    if splitmix64(counter ^ seed) & 1 == 1 {
                        board = mirror_board(&board);
                    }
                }
                transformed.push(board);
            }
            base = base.wrapping_add(chunk.len() as u64);
            f(&transformed)
        });
    }
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn scaled_init_size(input_size: usize, scale: f32) -> usize {
    let scale_squared = scale * scale;
    ((input_size as f32) / scale_squared).round().max(1.0) as usize
}

fn mirror_occ(occ: u64) -> u64 {
    let mut value = occ;
    value = ((value & 0x5555_5555_5555_5555) << 1)
        | ((value >> 1) & 0x5555_5555_5555_5555);
    value = ((value & 0x3333_3333_3333_3333) << 2)
        | ((value >> 2) & 0x3333_3333_3333_3333);
    ((value & 0x0F0F_0F0F_0F0F_0F0F) << 4)
        | ((value >> 4) & 0x0F0F_0F0F_0F0F_0F0F)
}

fn mirror_board(board: &ChessBoard) -> ChessBoard {
    let count = board.occ.count_ones() as usize;
    let mut pieces = [0u8; 32];
    for (index, slot) in pieces.iter_mut().enumerate().take(count) {
        *slot = (board.pcs[index / 2] >> (4 * (index & 1))) & 0x0F;
    }
    let mut start = [0usize; 8];
    let mut sizes = [0usize; 8];
    let mut offset = 0usize;
    for rank in 0..8 {
        start[rank] = offset;
        sizes[rank] = ((board.occ >> (rank * 8)) & 0xFF).count_ones() as usize;
        offset += sizes[rank];
    }
    let mut taken = [0usize; 8];
    let occ = mirror_occ(board.occ);
    let mut remaining = occ;
    let mut pcs = [0u8; 16];
    let mut index = 0usize;
    while remaining != 0 {
        let square = remaining.trailing_zeros() as usize;
        let rank = square / 8;
        let source = start[rank] + sizes[rank] - 1 - taken[rank];
        taken[rank] += 1;
        let piece = pieces[source];
        pcs[index / 2] |= piece << (4 * (index & 1));
        index += 1;
        remaining &= remaining - 1;
    }
    ChessBoard {
        occ,
        pcs,
        score: board.score,
        result: board.result,
        ksq: board.ksq ^ 7,
        opp_ksq: board.opp_ksq ^ 7,
        extra: board.extra,
    }
}

fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.first().map(String::as_str) == Some("convert") {
        convert_cli(&args[1..]);
    }
    if args.first().map(String::as_str) == Some("shuffle") {
        shuffle_cli(&args[1..]);
    }
    if args.first().map(String::as_str) == Some("arsp-export") {
        arsp_export_cli(&args[1..]);
    }
    let cfg = parse_args();
    match cfg.format {
        FormatVersion::V4 => dispatch_trainer(&cfg, Chess768),
        FormatVersion::V5 => {
            let king_buckets = cfg.king_buckets.unwrap_or(8);
            let layout = cfg
                .king_bucket_layout
                .unwrap_or_else(|| uniform_king_bucket_layout(king_buckets));
            println!(
                "v5 king buckets={} layout={:?}",
                king_buckets, layout
            );
            dispatch_trainer(&cfg, ChessBucketsMirrored::new(layout));
        }
    }
}

fn dispatch_trainer<I>(cfg: &Config, input: I)
where
    I: SparseInputType<RequiredDataType = ChessBoard>,
{
    match cfg.buckets {
        2 => run_trainer::<I, 2>(cfg, input),
        3 => run_trainer::<I, 3>(cfg, input),
        4 => run_trainer::<I, 4>(cfg, input),
        5 => run_trainer::<I, 5>(cfg, input),
        6 => run_trainer::<I, 6>(cfg, input),
        7 => run_trainer::<I, 7>(cfg, input),
        8 => run_trainer::<I, 8>(cfg, input),
        other => panic!("--buckets must be in 2..=8, got {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_matches_snapshot_811() {
        let recipe = compute_recipe(32_438_586, 330_000_000, 16_384, 100).unwrap();
        assert_eq!(recipe.batches_per_superbatch, 1980);
        assert_eq!(recipe.positions_per_superbatch, 32_440_320);
        assert_eq!(recipe.superbatches, 10);
        assert_eq!(recipe.total_positions, 324_403_200);
    }

    #[test]
    fn recipe_matches_v488() {
        let recipe = compute_recipe(13_885_109, 333_000_000, 16_384, 100).unwrap();
        assert_eq!(recipe.batches_per_superbatch, 847);
        assert_eq!(recipe.superbatches, 24);
    }

    #[test]
    fn recipe_enforces_ceiling_and_inputs() {
        let error = compute_recipe(1_000_000, 330_000_000, 16_384, 100).unwrap_err();
        assert!(error.contains("epoch ceiling"));
        let raised = compute_recipe(1_000_000, 330_000_000, 16_384, 400).unwrap();
        assert_eq!(raised.superbatches, 330);
        assert!(compute_recipe(0, 1_000_000, 16_384, 100).is_err());
        assert!(compute_recipe(1_000_000, 0, 16_384, 100).is_err());
        assert!(compute_recipe(1_000_000, 1_000_000, 0, 100).is_err());
        assert!(compute_recipe(1_000_000, 1_000_000, 16_384, 0).is_err());
        let minimum = compute_recipe(1_000_000, 1, 16_384, 100).unwrap();
        assert_eq!(minimum.superbatches, 1);
    }

    fn quantised_with_outputs(hidden: usize, outputs: &[i16]) -> Vec<u8> {
        let offset = INPUTS * hidden * 2 + hidden * 2;
        let buckets = BUCKETS;
        let count = buckets * 2 * hidden;
        assert_eq!(outputs.len(), count);
        let mut bytes = vec![0u8; offset + count * 2];
        for (index, value) in outputs.iter().enumerate() {
            let pos = offset + index * 2;
            bytes[pos..pos + 2].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn output_weight_stats_detect_saturation() {
        let mut outputs = vec![0i16; BUCKETS * 2 * 2];
        let quiet = output_weight_stats(
            &quantised_with_outputs(2, &outputs),
            1,
            2,
            BUCKETS,
        )
        .unwrap();
        assert_eq!(quiet.max_abs, 0);
        assert_eq!(quiet.near_limit, 0);

        outputs[0] = 120;
        outputs[1] = -127;
        outputs[2] = 128;
        let stats =
            output_weight_stats(&quantised_with_outputs(2, &outputs), 1, 2, BUCKETS).unwrap();
        assert_eq!(stats.max_abs, 128);
        assert_eq!(stats.near_limit, 3);
        assert_eq!(stats.at_limit, 1);
        assert_eq!(stats.above_limit, 1);
        assert_eq!(stats.total, BUCKETS * 2 * 2);
    }

    #[test]
    fn output_weight_stats_reject_short_buffers() {
        assert!(output_weight_stats(&[0u8; 8], 1, 2, BUCKETS).is_err());
    }

    #[test]
    fn scaled_init_size_halves_stdev_for_both_layers() {
        assert_eq!(scaled_init_size(768, 0.5), 3072);
        assert_eq!(scaled_init_size(1024, 0.5), 4096);
        assert_eq!(scaled_init_size(768, 1.0), 768);
    }

    #[test]
    fn mirror_board_moves_pieces_and_is_an_involution() {
        for fen in [
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        ] {
            let board = format!("{fen} | 17 | 1.0").parse::<ChessBoard>().unwrap();
            let mirrored = mirror_board(&board);
            assert_eq!(mirrored.score, board.score);
            assert_eq!(mirrored.result, board.result);
            assert_eq!(mirrored.ksq, board.ksq ^ 7);
            assert_eq!(mirrored.opp_ksq, board.opp_ksq ^ 7);
            assert_eq!(mirrored.occ, mirror_occ(board.occ));
            let mut before: Vec<_> = board
                .into_iter()
                .map(|(piece, square)| (piece, square ^ 7))
                .collect();
            let after: Vec<_> = mirrored.into_iter().collect();
            before.sort_unstable_by_key(|&(_, square)| square);
            assert_eq!(after, before);
            assert_eq!(mirror_board(&mirrored), board);
        }
        assert_eq!(mirror_occ(0x0000_0000_0000_0001), 0x0000_0000_0000_0080);
        assert_eq!(mirror_occ(0x8001_0000_0000_0000), 0x0180_0000_0000_0000);
    }
}
