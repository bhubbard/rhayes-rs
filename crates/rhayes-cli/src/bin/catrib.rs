//! `catrib` — Parse a RIB file and write formatted ASCII RIB back out.

use rhayes_rib::{RibParser, RibWriter};
use std::env;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

fn print_usage(prog: &str) {
    eprintln!("Usage: {prog} [options] <input.rib>");
    eprintln!("Options:");
    eprintln!("  -o <file>   Output to file (default: stdout)");
    eprintln!("  -ascii      Force ASCII output (default)");
    eprintln!("  -binary     Force binary output (not yet implemented)");
    eprintln!("  -e, --expand  Expand ReadArchive calls inline");
    eprintln!("  -h          Show this help");
}

fn run_with_writer<W: Write>(input: &PathBuf, expand_archives: bool, out: W) -> Result<(), String> {
    let mut parser = RibParser::new();
    parser.set_expand_archives(expand_archives);
    let mut rib_writer = RibWriter::new(out);
    parser
        .parse_file(input, &mut rib_writer)
        .map_err(|e| format!("Parse error: {e}"))?;
    rib_writer
        .flush()
        .map_err(|e| format!("Write error: {e}"))?;
    Ok(())
}

fn main() -> ExitCode {
    let mut all_args = env::args();
    let prog = all_args.next().unwrap_or_else(|| "catrib".to_owned());
    let args: Vec<String> = all_args.collect();

    let mut input_file: Option<PathBuf> = None;
    let mut output_file: Option<PathBuf> = None;
    let mut expand_archives = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" => {
                i += 1;
                if i >= args.len() {
                    eprintln!("Error: -o requires an argument");
                    return ExitCode::FAILURE;
                }
                output_file = Some(PathBuf::from(&args[i]));
            }
            "-ascii" => {}
            "-binary" => {
                eprintln!("Warning: Binary output not yet implemented, using ASCII");
            }
            "-e" | "--expand" => {
                expand_archives = true;
            }
            "-h" | "--help" => {
                print_usage(&prog);
                return ExitCode::SUCCESS;
            }
            other if other.starts_with('-') => {
                eprintln!("Unknown option: {other}");
                print_usage(&prog);
                return ExitCode::FAILURE;
            }
            path => {
                if input_file.is_some() {
                    eprintln!("Error: Multiple input files not supported");
                    return ExitCode::FAILURE;
                }
                input_file = Some(PathBuf::from(path));
            }
        }
        i += 1;
    }

    let Some(input) = input_file else {
        eprintln!("Error: No input file specified");
        print_usage(&prog);
        return ExitCode::FAILURE;
    };

    let result = if let Some(out_path) = output_file {
        match File::create(&out_path) {
            Ok(f) => run_with_writer(&input, expand_archives, BufWriter::new(f)),
            Err(e) => Err(format!("Failed to open '{}': {e}", out_path.display())),
        }
    } else {
        let stdout = io::stdout();
        run_with_writer(&input, expand_archives, BufWriter::new(stdout.lock()))
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("catrib: {msg}");
            ExitCode::FAILURE
        }
    }
}
