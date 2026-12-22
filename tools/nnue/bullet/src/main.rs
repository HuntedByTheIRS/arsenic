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
    nn::optimiser::AdamW,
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
use bulletformat::{BulletFormat, ChessBoard};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const BUCKETS: usize = 8;
const QA: i16 = 255;
const QB: i16 = 64;
const MAX_HIDDEN: usize = 1024;
const KING_BUCKET_LAYOUT_SIZE: usize = 32;
const MAX_KING_BUCKETS: usize = 16;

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
    hidden: usize,
    superbatches: usize,
    batch_size: usize,
    batches_per_superbatch: usize,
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
            hidden: 512,
            superbatches: 100,
            batch_size: 16_384,
            batches_per_superbatch: 1000,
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
  --hidden N          hidden size (default: 512, max: 1024)
  --superbatches N    training length (default: 100)
  --batch-size N      positions per batch (default: 16384)
  --batches-per-superbatch N  batches per superbatch (default: 1000)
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
            "--hidden" => cfg.hidden = parse_usize(&next(flag), flag),
            "--superbatches" => cfg.superbatches = parse_usize(&next(flag), flag),
            "--batch-size" => cfg.batch_size = parse_usize(&next(flag), flag),
            "--batches-per-superbatch" => {
                cfg.batches_per_superbatch = parse_usize(&next(flag), flag);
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
    if cfg.lr_schedule == LrScheduleKind::Step {
        let step = cfg.lr_step.unwrap_or((cfg.superbatches / 3).max(1));
        if step == 0 {
            panic!("--lr-step must be positive");
        }
        let reached = cfg.superbatches.saturating_sub(1) / step;
        let intended = cfg.superbatches / step;
        if reached < intended {
            panic!(
                "--lr-schedule step with step {step} over {} superbatches reaches {} drops, not the intended {}; pass --lr-step at most {} so the last drop applies",
                cfg.superbatches,
                reached,
                intended,
                cfg.superbatches.saturating_sub(1) / intended.max(1)
            );
        }
    }
    match cfg.format {
        FormatVersion::V4 => {
            if cfg.king_buckets.is_some() {
                panic!("--king-buckets requires --format v5");
            }
        }
        FormatVersion::V5 => {
            let king_buckets = cfg.king_buckets.unwrap_or(8);
            if king_buckets == 0 || king_buckets > MAX_KING_BUCKETS {
                panic!("--king-buckets must be in 1..={MAX_KING_BUCKETS}");
            }
        }
    }
    cfg
}

fn run_trainer<I>(cfg: &Config, input: I)
where
    I: SparseInputType<RequiredDataType = ChessBoard>,
{
    let hidden_size = cfg.hidden;
    let input_size = input.num_inputs();
    println!(
        "training {} network: format={} inputs={} hidden={} output_buckets={}",
        cfg.net_id,
        cfg.format.label(),
        input_size,
        hidden_size,
        BUCKETS
    );
    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(input)
        .output_buckets(MaterialCount::<BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w")
                .round()
                .quantise::<i16>(QB)
                .transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(move |builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0 = builder.new_affine("l0", input_size, hidden_size);
            let l1 = builder.new_affine("l1", 2 * hidden_size, BUCKETS);

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer).select(output_buckets)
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
            batches_per_superbatch: cfg.batches_per_superbatch,
            total_batches: cfg.superbatches.saturating_mul(cfg.batches_per_superbatch),
        }),
        LrScheduleKind::Step => {
            let step = cfg.lr_step.unwrap_or((cfg.superbatches / 3).max(1));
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
            batches_per_superbatch: cfg.batches_per_superbatch,
            start_superbatch: 1,
            end_superbatch: cfg.superbatches,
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
    if let Some(dataset) = &cfg.arsp {
        let loader = ArspDataLoader::new(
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
        });
        println!("{}", loader.summary());
        trainer.run(&schedule, &settings, &loader);
    } else {
        let file_refs: Vec<&str> = cfg.files.iter().map(String::as_str).collect();
        let dataloader = DirectSequentialDataLoader::new(&file_refs);
        trainer.run(&schedule, &settings, &dataloader);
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
        FormatVersion::V4 => run_trainer(&cfg, Chess768),
        FormatVersion::V5 => {
            let king_buckets = cfg.king_buckets.unwrap_or(8);
            let layout = uniform_king_bucket_layout(king_buckets);
            println!(
                "v5 king buckets={} layout={:?}",
                king_buckets, layout
            );
            run_trainer(&cfg, ChessBucketsMirrored::new(layout));
        }
    }
}
