//! `shader` — RenderMan Shading Language compiler (`.sl` -> `.slo`).

use rhayes_sl::{compile_source, slo};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn default_output(input: &Path) -> PathBuf {
    let s = input.to_string_lossy();
    if s.ends_with(".sl") {
        PathBuf::from(format!("{s}o"))
    } else {
        PathBuf::from(format!("{s}.slo"))
    }
}

fn usage() {
    eprintln!("Usage: shader [-o output.slo] input.sl");
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "-o" {
            i += 1;
            if i >= args.len() {
                usage();
                return ExitCode::FAILURE;
            }
            output_path = Some(PathBuf::from(&args[i]));
        } else if arg.starts_with('-') {
            eprintln!("shader: unknown option '{arg}'");
            usage();
            return ExitCode::FAILURE;
        } else {
            if input_path.is_some() {
                eprintln!("shader: multiple input files not supported");
                usage();
                return ExitCode::FAILURE;
            }
            input_path = Some(PathBuf::from(arg));
        }
        i += 1;
    }

    let Some(input) = input_path else {
        usage();
        return ExitCode::FAILURE;
    };
    let output = output_path.unwrap_or_else(|| default_output(&input));

    let source = match fs::read_to_string(&input) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("shader: cannot open '{}': {e}", input.display());
            return ExitCode::FAILURE;
        }
    };

    let prog = match compile_source(&source) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("shader: {}: {e}", input.display());
            return ExitCode::FAILURE;
        }
    };

    if let Err(e) = slo::write_slo(&output, &prog) {
        eprintln!("shader: failed to write '{}': {e}", output.display());
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
