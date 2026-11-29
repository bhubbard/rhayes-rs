//! RenderMan Shading Language (RSL) compiler, `.slo` binary codec, disassembler, and VM.

pub mod ast;
pub mod codegen;
pub mod disasm;
pub mod lex;
pub mod opcodes;
pub mod parse;
pub mod sema;
pub mod slo;
pub mod vm;

pub use opcodes::{ParamType, ShaderType};
pub use slo::SloError;
pub use vm::{
    ParamInfo, SLProgram, SLShader, ShadowReadCallback, TextureLoadCallback, VmCallbacks,
};

/// Errors produced while compiling RSL source code into VM bytecode.
#[derive(Debug, Clone, thiserror::Error)]
pub enum CompileError {
    /// Lexical or syntax errors produced by the parser.
    #[error("parse error: {}", .0.join("; "))]
    Parse(Vec<String>),
    /// Type-checking or semantic errors.
    #[error("semantic error: {}", .0.join("; "))]
    Sema(Vec<String>),
    /// Code generation errors.
    #[error("codegen error: {}", .0.join("; "))]
    Codegen(Vec<String>),
}

/// Compile RSL source text through `lex -> parse -> sema -> codegen`.
pub fn compile_source(source: &str) -> Result<SLProgram, CompileError> {
    let mut ast = parse::parse_source(source).map_err(CompileError::Parse)?;
    sema::analyze(&mut ast).map_err(CompileError::Sema)?;
    codegen::generate(&ast).map_err(CompileError::Codegen)
}
