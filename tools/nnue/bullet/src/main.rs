//! Train a TROXNNUE v4 or v5-compatible Bullet network on Arsenic data.
//!
//! Version 4 is `(768 -> hidden) x2 -> 1` with SCReLU and eight material
//! output buckets. Version 5 uses Bullet's `ChessBucketsMirrored` inputs with
//! configurable mirrored king buckets. The saved quantised format is
//! directly convertible with tools/nnue/bullet_export.py.

use bullet_lib::{
    game::{
        inputs::{Chess768, ChessBucketsMirrored, SparseInputType},
        outputs::MaterialCount,
    },
    nn::optimiser::AdamW,
    trainer::{
        save::SavedFormat,
        schedule::{
            TrainingSchedule, TrainingSteps, lr::CosineDecayLR,
            wdl::{self, WdlScheduler},
        },
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};
use bulletformat::{BulletFormat, ChessBoard};
use std::io::{BufRead, BufReader, BufWriter, Write};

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
    // Passing --wdl alone keeps a constant blend; --wdl with --wdl-end
    // gives a linear taper for datasets with real game outcomes.
    wdl: Option<f32>,
    wdl_end: Option<f32>,
    threads: usize,
    batch_queue_size: usize,
    eval_scale: f32,
    save_rate: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            files: Vec::new(),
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
              arsenic-bullet --data FILE [--data FILE ...] [options]

convert reads `<FEN> | <score> | <result>` text lines and writes BulletFormat .data

options:
  --out-dir DIR       checkpoint root (default: checkpoints)
  --net-id NAME       run name (default: arsenic-v4)
  --format v4|v5      TROXNNUE format version (default: v4)
  --king-buckets N    v5 mirrored king buckets (default: 8 with --format v5)
  --hidden N          hidden size (default: 512, max: 1024)
  --superbatches N    training length (default: 100)
  --batch-size N      positions per batch (default: 16384)
  --batches-per-superbatch N  batches per superbatch (default: 1000)
  --lr F              initial learning rate (default: 0.001)
  --final-lr F        final learning rate (default: 0.00001)
  --wdl F             constant WDL blend (default: 0.0)
  --wdl-end F         optional end for a linear taper; requires --wdl START
  --threads N         loader threads (default: 4)
  --batch-queue N     queued batches (default: 64)
  --eval-scale F      Bullet eval scale (default: 271.5856)
  --save-rate N       save every N superbatches (default: 10)

data files are BulletFormat .data files. Convert text data with the convert subcommand."#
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
    if cfg.files.is_empty() {
        eprintln!("at least one --data file is required");
        usage();
    }
    if cfg.hidden == 0 || cfg.hidden > MAX_HIDDEN {
        panic!("--hidden must be in 1..={MAX_HIDDEN}");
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
        lr_scheduler: CosineDecayLR {
            initial_lr: cfg.lr,
            final_lr: cfg.final_lr,
            final_superbatch: cfg.superbatches,
        },
        save_rate: cfg.save_rate,
    };
    let settings = LocalSettings {
        threads: cfg.threads,
        test_set: None,
        output_directory: &cfg.out_dir,
        batch_queue_size: cfg.batch_queue_size,
    };
    let file_refs: Vec<&str> = cfg.files.iter().map(String::as_str).collect();
    let dataloader = DirectSequentialDataLoader::new(&file_refs);

    trainer.run(&schedule, &settings, &dataloader);
}

fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.first().map(String::as_str) == Some("convert") {
        convert_cli(&args[1..]);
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
