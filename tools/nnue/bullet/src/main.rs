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
        schedule::{TrainingSchedule, TrainingSteps, lr::CosineDecayLR, wdl::ConstantWDL},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};

const INPUTS: usize = 768;
const BUCKETS: usize = 8;
const QA: i16 = 255;
const QB: i16 = 64;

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
    wdl: f32,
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
            wdl: 0.0,
            threads: 4,
            batch_queue_size: 64,
            eval_scale: 271.5856,
            save_rate: 10,
        }
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: arsenic-bullet --data FILE [--data FILE ...] [options]\n\
         \n\
         options:\n\
           --out-dir DIR       checkpoint root (default: checkpoints)\n\
           --net-id NAME       run name (default: arsenic-v4)\n\
           --hidden N          hidden size (default: 512)\n\
           --superbatches N    training length (default: 100)\n\
           --batch-size N      positions per batch (default: 16384)\n\
           --batches-per-superbatch N  batches per superbatch (default: 1000)\n\
           --lr F              initial learning rate (default: 0.001)\n\
           --final-lr F        final learning rate (default: 0.00001)\n\
           --wdl F             WDL blend weight (default: 0.0)\n\
           --threads N         loader threads (default: 4)\n\
           --batch-queue N     queued batches (default: 64)\n\
           --eval-scale F      Bullet eval scale (default: 271.5856)\n\
           --save-rate N       save every N superbatches (default: 10)\n\
         \n\
         data files must be BulletFormat .data files converted with bullet-utils."
    );
    std::process::exit(2);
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
            "--wdl" => cfg.wdl = parse_f32(&next(flag), flag),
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
    if cfg.hidden == 0 || cfg.hidden > 1024 {
        panic!("--hidden must be in 1..=1024");
    }
    cfg
}

fn main() {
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

    let schedule = TrainingSchedule {
        net_id: cfg.net_id.clone(),
        eval_scale: cfg.eval_scale,
        steps: TrainingSteps {
            batch_size: cfg.batch_size,
            batches_per_superbatch: cfg.batches_per_superbatch,
            start_superbatch: 1,
            end_superbatch: cfg.superbatches,
        },
        wdl_scheduler: ConstantWDL { value: cfg.wdl },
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
