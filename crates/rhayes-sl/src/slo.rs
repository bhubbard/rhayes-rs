//! Binary `.slo` shader bytecode codec (`RHSL` v1 format).

use crate::opcodes::{MAX_PARAMS, ParamType, ShaderType};
use crate::vm::{ParamInfo, SLProgram};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Magic header bytes for `.slo` files (`"RHSL"`).
pub const SLO_MAGIC: &[u8; 4] = b"RHSL";

/// Current `.slo` format version (`1`).
pub const SLO_VERSION: u16 = 1;

/// Errors returned when reading or writing `.slo` files.
#[derive(Debug, thiserror::Error)]
pub enum SloError {
    /// Underlying I/O error.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid file magic (expected `RHSL`).
    #[error("invalid .slo magic bytes")]
    InvalidMagic,
    /// Unsupported `.slo` format version.
    #[error("unsupported .slo version {0} (expected {SLO_VERSION})")]
    UnsupportedVersion(u16),
    /// Invalid shader type tag.
    #[error("invalid shader type: {0}")]
    InvalidShaderType(u8),
    /// Invalid parameter type tag.
    #[error("invalid parameter type: {0}")]
    InvalidParamType(u8),
    /// Malformed header or table length.
    #[error("corrupt .slo data: {0}")]
    Corrupt(&'static str),
}

fn write_nul_str(w: &mut impl Write, s: &str, max_bytes: usize) -> Result<(), SloError> {
    let bytes = s.as_bytes();
    let len = bytes.len().min(max_bytes.saturating_sub(1));
    let total_len = (len + 1) as u16;
    w.write_all(&total_len.to_ne_bytes())?;
    w.write_all(&bytes[..len])?;
    w.write_all(&[0_u8])?;
    Ok(())
}

fn read_u8(r: &mut impl Read) -> Result<u8, SloError> {
    let mut b = [0_u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16(r: &mut impl Read) -> Result<u16, SloError> {
    let mut b = [0_u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_ne_bytes(b))
}

fn read_u32(r: &mut impl Read) -> Result<u32, SloError> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_ne_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64, SloError> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_ne_bytes(b))
}

fn read_f32(r: &mut impl Read) -> Result<f32, SloError> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_ne_bytes(b))
}

fn read_nul_bytes(r: &mut impl Read, len: usize) -> Result<String, SloError> {
    if len == 0 {
        return Err(SloError::Corrupt("zero-length string"));
    }
    let mut buf = vec![0_u8; len];
    r.read_exact(&mut buf)?;
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(len - 1);
    Ok(String::from_utf8_lossy(&buf[..nul_pos]).into_owned())
}

/// Write a compiled [`SLProgram`] to `writer` in binary `.slo` format.
pub fn write_slo_writer(writer: &mut impl Write, prog: &SLProgram) -> Result<(), SloError> {
    writer.write_all(SLO_MAGIC)?;
    writer.write_all(&SLO_VERSION.to_ne_bytes())?;
    writer.write_all(&(prog.shader_type as u8).to_ne_bytes())?;

    let name_bytes = prog.shader_name.as_bytes();
    let name_copy_len = name_bytes.len().min(63);
    let name_len = (name_copy_len + 1) as u16;
    writer.write_all(&name_len.to_ne_bytes())?;

    let num_params = prog.params.len().min(MAX_PARAMS) as u16;
    writer.write_all(&num_params.to_ne_bytes())?;

    let num_regs = prog.num_regs as u16;
    writer.write_all(&num_regs.to_ne_bytes())?;

    let code_len = prog.code.len() as u32;
    writer.write_all(&code_len.to_ne_bytes())?;

    let const_count = prog.const_pool.len() as u32;
    writer.write_all(&const_count.to_ne_bytes())?;

    let string_count = prog.string_table.len() as u16;
    writer.write_all(&string_count.to_ne_bytes())?;

    // Shader name (NUL-terminated)
    writer.write_all(&name_bytes[..name_copy_len])?;
    writer.write_all(&[0_u8])?;

    // Parameter table
    for p in prog.params.iter().take(MAX_PARAMS) {
        write_nul_str(writer, &p.name, 64)?;
        writer.write_all(&(p.ty as u8).to_ne_bytes())?;
        writer.write_all(&(p.reg as u16).to_ne_bytes())?;
        writer.write_all(&(p.default_idx as u32).to_ne_bytes())?;
        writer.write_all(&(p.num_components as u8).to_ne_bytes())?;
    }

    // Code section
    for &word in &prog.code {
        writer.write_all(&word.to_ne_bytes())?;
    }

    // Constant pool
    for &c in &prog.const_pool {
        writer.write_all(&c.to_ne_bytes())?;
    }

    // String table
    for s in &prog.string_table {
        let bytes = s.as_bytes();
        let slen = (bytes.len() + 1) as u16;
        writer.write_all(&slen.to_ne_bytes())?;
        writer.write_all(bytes)?;
        writer.write_all(&[0_u8])?;
    }

    Ok(())
}

/// Read a compiled [`SLProgram`] from `reader` in binary `.slo` format.
pub fn read_slo_reader(reader: &mut impl Read) -> Result<SLProgram, SloError> {
    let mut magic = [0_u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != SLO_MAGIC {
        return Err(SloError::InvalidMagic);
    }

    let version = read_u16(reader)?;
    if version != SLO_VERSION {
        return Err(SloError::UnsupportedVersion(version));
    }

    let shader_type_raw = read_u8(reader)?;
    let shader_type =
        ShaderType::from_u8(shader_type_raw).ok_or(SloError::InvalidShaderType(shader_type_raw))?;

    let name_len = read_u16(reader)? as usize;
    if name_len == 0 || name_len > 64 {
        return Err(SloError::Corrupt("invalid shader_name_len"));
    }

    let num_params = read_u16(reader)? as usize;
    if num_params > MAX_PARAMS {
        return Err(SloError::Corrupt("num_params exceeds MAX_PARAMS"));
    }

    let num_regs = read_u16(reader)? as usize;
    let code_len = read_u32(reader)? as usize;
    let const_count = read_u32(reader)? as usize;
    let string_count = read_u16(reader)? as usize;

    let shader_name = read_nul_bytes(reader, name_len)?;

    let mut params = Vec::with_capacity(num_params);
    for _ in 0..num_params {
        let pname_len = read_u16(reader)? as usize;
        if pname_len == 0 || pname_len > 64 {
            return Err(SloError::Corrupt("invalid param name length"));
        }
        let name = read_nul_bytes(reader, pname_len)?;
        let ptype_raw = read_u8(reader)?;
        let ty = ParamType::from_u8(ptype_raw).ok_or(SloError::InvalidParamType(ptype_raw))?;
        let reg = read_u16(reader)? as usize;
        let default_idx = read_u32(reader)? as usize;
        let num_components = read_u8(reader)? as usize;
        params.push(ParamInfo {
            name,
            ty,
            reg,
            default_idx,
            num_components,
        });
    }

    let mut code = Vec::with_capacity(code_len);
    for _ in 0..code_len {
        code.push(read_u64(reader)?);
    }

    let mut const_pool = Vec::with_capacity(const_count);
    for _ in 0..const_count {
        const_pool.push(read_f32(reader)?);
    }

    let mut string_table = Vec::with_capacity(string_count);
    for _ in 0..string_count {
        let slen = read_u16(reader)? as usize;
        if slen == 0 {
            return Err(SloError::Corrupt("zero-length string table entry"));
        }
        string_table.push(read_nul_bytes(reader, slen)?);
    }

    Ok(SLProgram {
        code,
        const_pool,
        string_table,
        num_regs,
        shader_type,
        shader_name,
        params,
    })
}

/// Write a compiled [`SLProgram`] to a `.slo` file on disk.
pub fn write_slo(path: impl AsRef<Path>, prog: &SLProgram) -> Result<(), SloError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    write_slo_writer(&mut writer, prog)?;
    writer.flush()?;
    Ok(())
}

/// Read a `.slo` file from disk into a [`SLProgram`].
pub fn read_slo(path: impl AsRef<Path>) -> Result<SLProgram, SloError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    read_slo_reader(&mut reader)
}
