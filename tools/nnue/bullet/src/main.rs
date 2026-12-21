//! Train a TROXNNUE v4-compatible Bullet network on Arsenic data.
//!
//! Architecture: `(768 -> hidden) x2 -> 1` with SCReLU and eight material
//! output buckets. The saved quantised format is directly convertible with
//! tools/nnue/bullet_export.py.

use bullet_lib::{
    game::{inputs::Chess768, outputs::MaterialCount},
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

const INPUTS: usize = 768;
const BUCKETS: usize = 8;
const QA: i16 = 255;
const QB: i16 = 64;
const MAX_HIDDEN: usize = 1536;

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
    hidden: usize,
    superbatches: usize,
    batch_size: usize,
    batches_per_superbatch: usize,
    lr: f32,
    final_lr: f32,
    // None means the default scored-game taper from 0.3 to 0.75. Passing
    // --wdl alone keeps a constant blend for static score labels.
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
            eval_scale: 400.0,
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
  --hidden N          hidden size (default: 512, max: 1536)
  --superbatches N    training length (default: 100)
  --batch-size N      positions per batch (default: 16384)
  --batches-per-superbatch N  batches per superbatch (default: 1000)
  --lr F              initial learning rate (default: 0.001)
  --final-lr F        final learning rate (default: 0.00001)
  --wdl F             constant WDL blend, or start when --wdl-end is given
  --wdl-end F         end WDL blend (default schedule: 0.3 to 0.75)
  --threads N         loader threads (default: 4)
  --batch-queue N     queued batches (default: 64)
  --eval-scale F      Bullet eval scale (default: 400)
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
    cfg
}

fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.first().map(String::as_str) == Some("convert") {
        convert_cli(&args[1..]);
    }
    let cfg = parse_args();
    let hidden_size = cfg.hidden;

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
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
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0 = builder.new_affine("l0", INPUTS, hidden_size);
            let l1 = builder.new_affine("l1", 2 * hidden_size, BUCKETS);

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer).select(output_buckets)
        });

    let wdl_schedule = match (cfg.wdl, cfg.wdl_end) {
        (None, None) => WdlSchedule::Linear(wdl::LinearWDL { start: 0.3, end: 0.75 }),
        (Some(value), None) => WdlSchedule::Constant(wdl::ConstantWDL { value }),
        (Some(start), Some(end)) => WdlSchedule::Linear(wdl::LinearWDL { start, end }),
        (None, Some(end)) => WdlSchedule::Linear(wdl::LinearWDL { start: 0.3, end }),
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
