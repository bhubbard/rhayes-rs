//! `render` — Parse a RIB file and render it using the REYES pipeline.

use rhayes_ri::RiContext;
use rhayes_rib::RibParser;
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

fn usage() {
    eprintln!("Usage: render [-v] [-p] <file.rib>");
    eprintln!("  -v, --verbose   Enable statistics output (use twice for detailed stats)");
    eprintln!("  -p, --progress  Show progress bar during rendering");
    eprintln!("Parses a RIB file and renders it.");
}

fn main() -> ExitCode {
    let mut verbose = 0_i32;
    let mut progress = false;
    let mut filename: Option<PathBuf> = None;

    for arg in env::args().skip(1) {
        match arg.as_str() {
            "-v" | "--verbose" => verbose += 1,
            "-p" | "--progress" => progress = true,
            "-h" | "--help" => {
                usage();
                return ExitCode::SUCCESS;
            }
            s if s.starts_with('-') => {
                eprintln!("render: unknown option '{s}'");
                usage();
                return ExitCode::FAILURE;
            }
            s => filename = Some(PathBuf::from(s)),
        }
    }

    let Some(path) = filename else {
        usage();
        return ExitCode::FAILURE;
    };

    let mut ctx = RiContext::new()
        .with_verbose(verbose)
        .with_progress(progress);

    let mut parser = RibParser::new();
    if let Err(e) = parser.parse_file(&path, &mut ctx) {
        eprintln!("render: parse error: {e}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
