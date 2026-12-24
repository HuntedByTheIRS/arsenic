use std::fs;
use std::path::PathBuf;

use axcp::low::{
    decode_frame, decode_sequence_frame, encode_bullet_records, encode_frame,
    encode_sequence_frame, find_sequence_mode, format_fen, parse_line, parse_shard_header,
    serialize_shard_header, Model, ModelTrainer, Record, Schema, ShardHeader, ShardReader,
    ShardWriter,
};
use axcp::{pack_lines, Dataset, DedupMode, Manifest, ModelEntry, PackOptions, ShardEntry};

const LINES: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 25 | 1-0",
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1 | -15 | 0-1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1 | 120 | 1/2-1/2",
    "4k3/8/8/8/8/8/8/4K3 b - - 0 1 | 50 | 0.2500",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4 | 30 | 1/2-1/2",
];

fn temp_dir(name: &str) -> PathBuf {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let dir = base.join(format!("axcp-bindings-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temporary test directory");
    dir
}

fn sample_records() -> Vec<Record> {
    LINES
        .iter()
        .map(|line| parse_line(line).expect("parse sample line"))
        .collect()
}

fn train_model(records: &[Record], schema: Schema) -> Model {
    let mut trainer = ModelTrainer::new(schema).expect("create trainer");
    trainer.add_records(records).expect("add records");
    trainer.finish().expect("finish model")
}

fn same_record(left: &Record, right: &Record) -> bool {
    left.board == right.board
        && left.has_score == right.has_score
        && left.score == right.score
        && left.result_basis == right.result_basis
        && left.castling == right.castling
        && left.ep_file == right.ep_file
}

#[test]
fn default_models_and_text_roundtrip() {
    let model = Model::default_for_schema(Schema::V4).expect("load embedded v4 model");
    assert_eq!(model.schema(), Schema::V4);
    assert_eq!(
        model.sha256_hex().expect("hash embedded model"),
        "6818b9a5cca06cf2b96d259ce224e5a87a8d360d656fec316f78dc10c7857080"
    );

    let record = Record::parse_line(LINES[0]).expect("parse starting position");
    assert_eq!(record.score, 25);
    assert_eq!(record.result_basis, 10_000);
    assert!(record.has_score);
    assert!(record.validate().is_ok());
    assert_eq!(
        format_fen(&record).expect("format canonical FEN"),
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    );
    assert_eq!(
        record.to_text().expect("format canonical text"),
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 25 | 1-0"
    );
    assert_eq!(record.to_bullet().expect("encode bullet record").len(), 32);

    let records = sample_records();
    let bullets = encode_bullet_records(&records).expect("encode bullet records");
    assert_eq!(bullets.len(), records.len());
    assert_eq!(
        bullets[0],
        record.to_bullet().expect("encode single bullet")
    );

    assert!(Record::parse_line("not a position").is_err());
    assert!(record.supported_by_schema(Schema::V4));
}

#[test]
fn frame_and_sequence_roundtrip() {
    let model = Model::default_v4().expect("load embedded v4 model");
    let records = sample_records();

    let frame = encode_frame(&records, &model).expect("encode frame");
    let decoded = decode_frame(&frame, &model).expect("decode frame");
    assert_eq!(decoded.len(), records.len());
    for (left, right) in records.iter().zip(decoded.iter()) {
        assert!(same_record(left, right));
    }

    let sequence = encode_sequence_frame(&records, &model).expect("encode sequence frame");
    let decoded_sequence = decode_sequence_frame(&sequence, &model).expect("decode sequence");
    assert_eq!(decoded_sequence.len(), records.len());
    for (left, right) in records.iter().zip(decoded_sequence.iter()) {
        assert!(same_record(left, right));
    }

    let mut reusable = Vec::new();
    axcp::low::encode_frame_into(&records, &model, &mut reusable).expect("encode into buffer");
    assert_eq!(reusable, frame);
    let mut decoded_into = Vec::new();
    axcp::low::decode_frame_into(&frame, &model, &mut decoded_into).expect("decode into buffer");
    assert_eq!(decoded_into.len(), records.len());
    assert!(find_sequence_mode(&records[0], &records[1]) <= 4);

    let mut corrupt = frame.clone();
    corrupt[0] ^= 0xff;
    assert!(decode_frame(&corrupt, &model).is_err());
}

#[test]
fn model_training_and_serialization() {
    let records = sample_records();
    let mut trainer = ModelTrainer::new(Schema::V4).expect("create trainer");
    trainer.add_records(&records).expect("add training records");
    let model = trainer.finish().expect("finish training");
    assert_eq!(model.schema(), Schema::V4);

    let bytes = model.to_bytes().expect("serialize model");
    assert_eq!(bytes.len(), 96_598);
    let parsed = Model::parse_bytes(&bytes).expect("parse serialized model");
    assert_eq!(parsed.sha256(), model.sha256());

    let dir = temp_dir("model");
    let path = dir.join("trained.axcpm");
    model.save(&path).expect("save model");
    let loaded = Model::from_file(&path).expect("load model");
    assert_eq!(loaded.sha256(), model.sha256());
    assert_eq!(
        loaded.try_clone().expect("clone model").sha256(),
        model.sha256()
    );

    let trained_lines =
        ModelTrainer::train_lines(Schema::V4, LINES.iter().copied()).expect("train from lines");
    assert_eq!(trained_lines.schema(), Schema::V4);
}

#[test]
fn shard_header_and_io() {
    let records = sample_records();
    let model = train_model(&records, Schema::V4);
    let digest = model.sha256().expect("hash model");

    let header = ShardHeader {
        shard_id: 0x1234_5678_9abc_def0,
        model_sha256: digest,
        nominal_frame_records: 4,
        ..ShardHeader::default()
    };
    let header_bytes = serialize_shard_header(&header).expect("serialize header");
    assert_eq!(
        parse_shard_header(&header_bytes).expect("parse header"),
        header
    );

    let dir = temp_dir("shard");
    let path = dir.join("shard.axcp");
    let mut writer = ShardWriter::new().expect("create writer");
    writer.open(&path, &header).expect("open shard writer");
    writer
        .write_frame(&records[..3], &model)
        .expect("write first frame");
    writer
        .write_frame(&records[3..], &model)
        .expect("write second frame");
    assert_eq!(writer.frame_count(), 2);
    assert_eq!(writer.record_count(), records.len() as u64);
    writer.finish().expect("finish shard");

    let mut reader = ShardReader::new().expect("create reader");
    reader.open(&path).expect("open shard reader");
    assert_eq!(reader.header().expect("read header"), header);
    assert_eq!(reader.frame_count(), 2);
    assert_eq!(reader.record_count(), records.len() as u64);
    let directory = reader.directory().expect("read directory");
    assert_eq!(directory.len(), 2);
    assert_eq!(directory[0].frame_offset, 64);
    assert_eq!(
        directory[1].frame_offset,
        directory[0].frame_offset + u64::from(directory[0].frame_bytes)
    );
    let first = reader.read_frame(0, &model).expect("read first frame");
    let second = reader.read_frame(1, &model).expect("read second frame");
    assert_eq!(first.len(), 3);
    assert_eq!(second.len(), 2);
    for (left, right) in records.iter().zip(first.iter().chain(second.iter())) {
        assert!(same_record(left, right));
    }

    let bytes = fs::read(&path).expect("read shard bytes");
    let bad_path = dir.join("bad.axcp");
    let mut bad = bytes;
    bad[0] = b'X';
    fs::write(&bad_path, bad).expect("write corrupted shard");
    let mut bad_reader = ShardReader::new().expect("create bad reader");
    assert!(bad_reader.open(&bad_path).is_err());
}

#[test]
fn dataset_pack_decode_verify() {
    let dir = temp_dir("dataset");
    let dataset_dir = dir.join("data");
    let model = Model::default_v4().expect("load embedded v4 model");
    let stats = pack_lines(
        &dataset_dir,
        LINES.iter().copied(),
        &model,
        PackOptions::default(),
    )
    .expect("pack lines");
    assert_eq!(stats.input_positions, LINES.len() as u64);
    assert_eq!(stats.appended_positions, LINES.len() as u64);
    assert_eq!(stats.appended_shards, 1);

    let dataset = Dataset::open(&dataset_dir).expect("open dataset");
    let info = dataset.info();
    assert_eq!(info.schema, Schema::V4);
    assert_eq!(info.positions, LINES.len() as u64);
    assert_eq!(info.models, 1);
    assert_eq!(info.shards, 1);
    assert_eq!(dataset.manifest().positions, info.positions);

    let records = dataset.read_all().expect("read dataset");
    assert_eq!(records.len(), LINES.len());
    for record in &records {
        assert!(record.validate().is_ok());
    }
    let text = dataset.decode_text().expect("decode dataset text");
    assert_eq!(text.lines().count(), LINES.len());
    let mut sink = Vec::new();
    assert_eq!(
        dataset
            .write_text(&mut sink, Some(2))
            .expect("write limited text"),
        2
    );
    assert_eq!(String::from_utf8(sink).expect("utf8").lines().count(), 2);
    let report = dataset.verify().expect("verify dataset");
    assert_eq!(report.shards, 1);
    assert_eq!(report.positions, LINES.len() as u64);
    assert_eq!(report.models, 1);

    let mut writer = axcp::DatasetWriter::open(
        &dataset_dir,
        &model,
        PackOptions {
            frame_records: 2,
            shard_bytes: 0,
            dedup: DedupMode::Frame,
            preserve_fen: false,
        },
    )
    .expect("open dataset writer for append");
    writer
        .add_records(&records)
        .expect("append existing records");
    let appended = writer.finish().expect("finish append");
    assert_eq!(appended.appended_positions, LINES.len() as u64);
    assert_eq!(appended.skipped_duplicates, 0);
    let dataset = Dataset::open(&dataset_dir).expect("reopen dataset");
    assert_eq!(dataset.info().positions, (LINES.len() * 2) as u64);

    let duplicate_stats = pack_lines(
        &dataset_dir,
        [LINES[0], LINES[0]],
        &model,
        PackOptions {
            dedup: DedupMode::Frame,
            ..PackOptions::default()
        },
    )
    .expect("pack duplicate lines");
    assert_eq!(duplicate_stats.skipped_duplicates, 1);
    let dataset = Dataset::open(&dataset_dir).expect("reopen after dedup");
    assert_eq!(dataset.info().positions, (LINES.len() * 2 + 1) as u64);
    dataset.verify().expect("verify after append");
}

#[test]
fn preserve_fen_schema3_roundtrip() {
    let dir = temp_dir("preserve");
    let dataset_dir = dir.join("data");
    let model = Model::default_for_schema(Schema::V3).expect("load embedded v3 model");
    let line = "4k3/8/8/8/8/8/8/4K3 b - - 17 99 | 0 | 1-0";
    let stats = pack_lines(
        &dataset_dir,
        [line],
        &model,
        PackOptions {
            preserve_fen: true,
            dedup: DedupMode::None,
            ..PackOptions::default()
        },
    )
    .expect("pack schema 3 line");
    assert_eq!(stats.appended_positions, 1);
    let dataset = Dataset::open(&dataset_dir).expect("open schema 3 dataset");
    assert_eq!(dataset.manifest().schema_id, Schema::V3);
    assert_eq!(
        dataset.decode_text().expect("decode schema 3 text"),
        format!("{line}\n")
    );
    dataset.verify().expect("verify schema 3 dataset");
}

#[test]
fn manifest_roundtrip() {
    let dir = temp_dir("manifest");
    let path = dir.join("manifest.json");
    let mut manifest = Manifest::default();
    manifest.models.push(ModelEntry {
        file: "models/abc.axcpm".to_owned(),
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".to_owned(),
        bytes: 96_598,
    });
    manifest.shards.push(ShardEntry {
        file: "shards/shard-0000000000000001.axcp".to_owned(),
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".to_owned(),
        bytes: 1234,
        positions: 10,
        frames: 2,
        shard_id: 1,
        model: manifest.models[0].sha256.clone(),
    });
    manifest.recompute_positions();
    manifest.save(&path).expect("save manifest");
    let loaded = Manifest::load(&path).expect("load manifest");
    assert_eq!(loaded, manifest);
}
