use std::env;
use std::path::{Path, PathBuf};

const TRIOXIDE_SOURCES: &[&str] = &[
    "attack/attack.cpp",
    "fen/fen.cpp",
    "movegen/movegen.cpp",
    "position/position.cpp",
    "util/util.cpp",
    "zobrist/zobrist.cpp",
];

fn add_axcp_sources(build: &mut cc::Build, axcp: &Path) {
    let src_dir = axcp.join("src");
    let mut sources: Vec<PathBuf> = std::fs::read_dir(&src_dir)
        .expect("AXCP source directory is present")
        .filter_map(|entry| entry.ok().map(|item| item.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "cpp"))
        .filter(|path| path.file_name().is_some_and(|name| name != "main.cpp"))
        .collect();
    sources.sort();
    for source in sources {
        println!("cargo:rerun-if-changed={}", source.display());
        build.file(source);
    }
}

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("manifest directory"));
    let axcp = root.join("axcp");
    let trioxide = root.join("libtrioxide");

    for path in [
        axcp.join("include"),
        trioxide.join("include"),
        axcp.join("rust").join("cpp"),
    ] {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!("cargo:rerun-if-changed=axcp/rust/build.rs");

    let mut build = cc::Build::new();
    build.cpp(true);
    build.std("c++23");
    build.include(axcp.join("include"));
    build.include(trioxide.join("include"));
    add_axcp_sources(&mut build, &axcp);
    for source in TRIOXIDE_SOURCES {
        let path = trioxide.join(source);
        println!("cargo:rerun-if-changed={}", path.display());
        build.file(path);
    }
    let bridge = axcp.join("rust").join("cpp").join("axcp_ffi.cpp");
    println!("cargo:rerun-if-changed={}", bridge.display());
    build.file(bridge);
    build.flag_if_supported("-fconstexpr-ops-limit=200000000");
    build.flag_if_supported("-fconstexpr-steps=200000000");
    build.compile("axcp_cpp");
}
