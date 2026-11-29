//! `sldis` — RenderMan Shading Language `.slo` bytecode disassembler.

use rhayes_sl::{disasm, slo};
use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 1 || args[0] == "-h" || args[0] == "--help" {
        eprintln!("Usage: sldis <file.slo>");
        return if args.len() == 1 && (args[0] == "-h" || args[0] == "--help") {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    let path = &args[0];
    let prog = match slo::read_slo(path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("sldis: failed to read '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };

    print!("{}", disasm::disassemble(&prog));
    ExitCode::SUCCESS
}
