//! Bytecode disassembler for compiled [`SLProgram`] shaders.

use crate::opcodes::{
    Opcode, R_CI, R_CL, R_CS, R_DPDU, R_DPDV, R_DU, R_DV, R_E, R_I, R_L, R_N, R_NG, R_OI, R_OS,
    R_P, R_PS, R_PW, R_S, R_T, R_U, R_V, decode_dst, decode_flags, decode_op, decode_src1,
    decode_src2,
};
use crate::vm::SLProgram;
use std::fmt::Write as _;

#[derive(Debug, Clone, Copy)]
enum OpcodeFormat {
    None,
    Dst,
    DstSrc1,
    DstSrc12,
    FConst,
    VConst,
    FMov,
    VMov,
    FTov,
    Jump,
    JumpCond,
    IllumBegin,
    IllumEnd,
    Texture,
    Noise1F,
    Noise2F,
    Noise3D,
    Transform,
    Printf,
    Call,
    DuDv,
    Area,
    VComp,
    VSetComp,
    Specular,
    SolarBegin,
}

fn opcode_info(op: Opcode) -> (&'static str, OpcodeFormat) {
    match op {
        Opcode::FAdd => ("fadd", OpcodeFormat::DstSrc12),
        Opcode::FSub => ("fsub", OpcodeFormat::DstSrc12),
        Opcode::FMul => ("fmul", OpcodeFormat::DstSrc12),
        Opcode::FDiv => ("fdiv", OpcodeFormat::DstSrc12),
        Opcode::FMod => ("fmod", OpcodeFormat::DstSrc12),
        Opcode::FPow => ("fpow", OpcodeFormat::DstSrc12),
        Opcode::FMin => ("fmin", OpcodeFormat::DstSrc12),
        Opcode::FMax => ("fmax", OpcodeFormat::DstSrc12),
        Opcode::FAtan2 => ("fatan2", OpcodeFormat::DstSrc12),

        Opcode::FNeg => ("fneg", OpcodeFormat::DstSrc1),
        Opcode::FAbs => ("fabs", OpcodeFormat::DstSrc1),
        Opcode::FSqrt => ("fsqrt", OpcodeFormat::DstSrc1),
        Opcode::FFloor => ("ffloor", OpcodeFormat::DstSrc1),
        Opcode::FCeil => ("fceil", OpcodeFormat::DstSrc1),
        Opcode::FSign => ("fsign", OpcodeFormat::DstSrc1),
        Opcode::FRound => ("fround", OpcodeFormat::DstSrc1),

        Opcode::FSin => ("fsin", OpcodeFormat::DstSrc1),
        Opcode::FCos => ("fcos", OpcodeFormat::DstSrc1),
        Opcode::FTan => ("ftan", OpcodeFormat::DstSrc1),
        Opcode::FAsin => ("fasin", OpcodeFormat::DstSrc1),
        Opcode::FAcos => ("facos", OpcodeFormat::DstSrc1),
        Opcode::FAtan => ("fatan", OpcodeFormat::DstSrc1),
        Opcode::FExp => ("fexp", OpcodeFormat::DstSrc1),
        Opcode::FLog => ("flog", OpcodeFormat::DstSrc1),

        Opcode::VAdd => ("vadd", OpcodeFormat::DstSrc12),
        Opcode::VSub => ("vsub", OpcodeFormat::DstSrc12),
        Opcode::VMul => ("vmul", OpcodeFormat::DstSrc12),
        Opcode::VDiv => ("vdiv", OpcodeFormat::DstSrc12),
        Opcode::VSMul => ("vsmul", OpcodeFormat::DstSrc12),
        Opcode::VSDiv => ("vsdiv", OpcodeFormat::DstSrc12),
        Opcode::Dot => ("dot", OpcodeFormat::DstSrc12),
        Opcode::Cross => ("cross", OpcodeFormat::DstSrc12),
        Opcode::Faceforward => ("faceforward", OpcodeFormat::DstSrc12),
        Opcode::Reflect => ("reflect", OpcodeFormat::DstSrc12),

        Opcode::VNeg => ("vneg", OpcodeFormat::DstSrc1),
        Opcode::Length => ("length", OpcodeFormat::DstSrc1),
        Opcode::Normalize => ("normalize", OpcodeFormat::DstSrc1),
        Opcode::Distance => ("distance", OpcodeFormat::DstSrc12),

        Opcode::VComp => ("vcomp", OpcodeFormat::VComp),
        Opcode::VSetComp => ("vsetcomp", OpcodeFormat::VSetComp),

        Opcode::FEq => ("feq", OpcodeFormat::DstSrc12),
        Opcode::FNe => ("fne", OpcodeFormat::DstSrc12),
        Opcode::FLt => ("flt", OpcodeFormat::DstSrc12),
        Opcode::FLe => ("fle", OpcodeFormat::DstSrc12),
        Opcode::FGt => ("fgt", OpcodeFormat::DstSrc12),
        Opcode::FGe => ("fge", OpcodeFormat::DstSrc12),
        Opcode::And => ("and", OpcodeFormat::DstSrc12),
        Opcode::Or => ("or", OpcodeFormat::DstSrc12),
        Opcode::Not => ("not", OpcodeFormat::DstSrc1),

        Opcode::FMov => ("fmov", OpcodeFormat::FMov),
        Opcode::VMov => ("vmov", OpcodeFormat::VMov),
        Opcode::FConst => ("fconst", OpcodeFormat::FConst),
        Opcode::VConst => ("vconst", OpcodeFormat::VConst),
        Opcode::FTov => ("ftov", OpcodeFormat::FTov),

        Opcode::Jump => ("jump", OpcodeFormat::Jump),
        Opcode::JumpIf => ("jump_if", OpcodeFormat::JumpCond),
        Opcode::JumpIfNot => ("jump_ifnot", OpcodeFormat::JumpCond),

        Opcode::IlluminanceBegin => ("illuminance_begin", OpcodeFormat::IllumBegin),
        Opcode::IlluminanceEnd => ("illuminance_end", OpcodeFormat::IllumEnd),
        Opcode::IlluminateBegin => ("illuminate_begin", OpcodeFormat::IllumBegin),
        Opcode::IlluminateEnd => ("illuminate_end", OpcodeFormat::IllumEnd),
        Opcode::SolarBegin => ("solar_begin", OpcodeFormat::SolarBegin),
        Opcode::SolarEnd => ("solar_end", OpcodeFormat::IllumEnd),
        Opcode::Ambient => ("ambient", OpcodeFormat::Dst),
        Opcode::Diffuse => ("diffuse", OpcodeFormat::DstSrc1),
        Opcode::Specular => ("specular", OpcodeFormat::Specular),

        Opcode::Texture => ("texture", OpcodeFormat::Texture),
        Opcode::Shadow => ("shadow", OpcodeFormat::Texture),
        Opcode::EnvMap => ("envmap", OpcodeFormat::Texture),
        Opcode::Noise1 => ("noise1", OpcodeFormat::Noise1F),
        Opcode::Noise2 => ("noise2", OpcodeFormat::Noise2F),
        Opcode::Noise3 => ("noise3", OpcodeFormat::Noise3D),
        Opcode::PNoise => ("pnoise", OpcodeFormat::Noise2F),
        Opcode::CellNoise => ("cellnoise", OpcodeFormat::Noise1F),

        Opcode::Transform => ("transform", OpcodeFormat::Transform),
        Opcode::NTransform => ("ntransform", OpcodeFormat::Transform),
        Opcode::VTransform => ("vtransform", OpcodeFormat::Transform),
        Opcode::TransformInv => ("transform_inv", OpcodeFormat::Transform),
        Opcode::NTransformInv => ("ntransform_inv", OpcodeFormat::Transform),
        Opcode::VTransformInv => ("vtransform_inv", OpcodeFormat::Transform),
        Opcode::Du => ("du", OpcodeFormat::DuDv),
        Opcode::Dv => ("dv", OpcodeFormat::DuDv),
        Opcode::Area => ("area", OpcodeFormat::Area),
        Opcode::CalcNormal => ("calcnormal", OpcodeFormat::DstSrc1),
        Opcode::Printf => ("printf", OpcodeFormat::Printf),

        Opcode::Call => ("call", OpcodeFormat::Call),
        Opcode::Ret => ("ret", OpcodeFormat::None),
        Opcode::Halt => ("halt", OpcodeFormat::None),
    }
}

const BUILTIN_REG_NAMES: &[(u16, &str)] = &[
    (R_P, "P"),
    (R_N, "N"),
    (R_NG, "Ng"),
    (R_I, "I"),
    (R_E, "E"),
    (R_CS, "Cs"),
    (R_OS, "Os"),
    (R_CI, "Ci"),
    (R_OI, "Oi"),
    (R_S, "s"),
    (R_T, "t"),
    (R_U, "u"),
    (R_V, "v"),
    (R_DU, "du"),
    (R_DV, "dv"),
    (R_L, "L"),
    (R_CL, "Cl"),
    (R_PW, "Pw"),
    (R_PS, "Ps"),
    (R_DPDU, "dPdu"),
    (R_DPDV, "dPdv"),
];

fn reg_name(reg: u16, prog: &SLProgram) -> String {
    for &(r, name) in BUILTIN_REG_NAMES {
        if reg == r {
            return name.to_string();
        }
    }
    for p in &prog.params {
        if p.reg == reg as usize {
            return p.name.clone();
        }
    }
    format!("r{reg}")
}

fn collect_labels(prog: &SLProgram) -> Vec<u16> {
    let mut labels = Vec::new();
    for &word in &prog.code {
        let Some(op) = Opcode::from_u8(decode_op(word)) else {
            continue;
        };
        if matches!(
            op,
            Opcode::Jump
                | Opcode::JumpIf
                | Opcode::JumpIfNot
                | Opcode::Call
                | Opcode::IlluminanceBegin
                | Opcode::IlluminateBegin
                | Opcode::SolarBegin
                | Opcode::IlluminanceEnd
                | Opcode::IlluminateEnd
                | Opcode::SolarEnd
        ) {
            let target = decode_dst(word);
            if !labels.contains(&target) {
                labels.push(target);
            }
        }
    }
    labels.sort_unstable();
    labels
}

fn find_label(labels: &[u16], pc: u16) -> Option<usize> {
    labels.binary_search(&pc).ok()
}

/// Disassemble a compiled [`SLProgram`] into human-readable assembly text.
pub fn disassemble(prog: &SLProgram) -> String {
    let mut out = String::new();

    let _ = writeln!(
        out,
        "; Shader: {} \"{}\"",
        prog.shader_type.as_str(),
        prog.shader_name
    );
    let _ = writeln!(out, "; Registers: {}", prog.num_regs);
    let _ = writeln!(out, "; Parameters: {}", prog.params.len());

    for p in &prog.params {
        let _ = write!(out, ";   [{}]  {} {} = ", p.reg, p.ty.as_str(), p.name);
        if p.num_components == 1 {
            if let Some(&val) = prog.const_pool.get(p.default_idx) {
                let _ = write!(out, "{val}");
            } else {
                out.push('?');
            }
        } else {
            out.push('(');
            for j in 0..p.num_components {
                if j > 0 {
                    out.push_str(", ");
                }
                if let Some(&val) = prog.const_pool.get(p.default_idx + j) {
                    let _ = write!(out, "{val}");
                } else {
                    out.push('?');
                }
            }
            out.push(')');
        }
        out.push('\n');
    }

    let _ = writeln!(out, "; Constants: {} floats", prog.const_pool.len());
    for (i, &c) in prog.const_pool.iter().enumerate() {
        let _ = writeln!(out, ";   [{i}] {c}");
    }

    let _ = writeln!(out, "; Strings: {} entries", prog.string_table.len());
    for (i, s) in prog.string_table.iter().enumerate() {
        let _ = writeln!(out, ";   [{i}] \"{s}\"");
    }

    let _ = writeln!(out, "; Code: {} instructions\n", prog.code.len());

    let labels = collect_labels(prog);

    for (i, &word) in prog.code.iter().enumerate() {
        let op_byte = decode_op(word);
        let flags = decode_flags(word);
        let dst = decode_dst(word);
        let src1 = decode_src1(word);
        let src2 = decode_src2(word);

        if let Some(lbl) = find_label(&labels, i as u16) {
            let _ = writeln!(out, "L{lbl}:");
        }

        let (mnem, fmt) = Opcode::from_u8(op_byte).map_or(("???", OpcodeFormat::None), opcode_info);

        let _ = write!(
            out,
            "  {i:04x}  {op_byte:02x}.{flags:02x}.{dst:04x}.{src1:04x}.{src2:04x}    {mnem:<15}"
        );

        let rd = reg_name(dst, prog);
        let rs1 = reg_name(src1, prog);
        let rs2 = reg_name(src2, prog);

        match fmt {
            OpcodeFormat::None => {}
            OpcodeFormat::Dst => out.push_str(&rd),
            OpcodeFormat::DstSrc1
            | OpcodeFormat::FMov
            | OpcodeFormat::VMov
            | OpcodeFormat::FTov
            | OpcodeFormat::Noise1F
            | OpcodeFormat::Noise3D
            | OpcodeFormat::DuDv
            | OpcodeFormat::Area => {
                let _ = write!(out, "{rd}, {rs1}");
            }
            OpcodeFormat::DstSrc12 | OpcodeFormat::Noise2F | OpcodeFormat::Specular => {
                let _ = write!(out, "{rd}, {rs1}, {rs2}");
            }
            OpcodeFormat::FConst => {
                if let Some(&val) = prog.const_pool.get(src1 as usize) {
                    let _ = write!(out, "{rd}, {val}");
                } else {
                    let _ = write!(out, "{rd}, const[{src1}]");
                }
            }
            OpcodeFormat::VConst => {
                let s = src1 as usize;
                if s + 2 < prog.const_pool.len() {
                    let _ = write!(
                        out,
                        "{rd}, ({}, {}, {})",
                        prog.const_pool[s],
                        prog.const_pool[s + 1],
                        prog.const_pool[s + 2]
                    );
                } else {
                    let _ = write!(out, "{rd}, const[{s}..{}]", s + 2);
                }
            }
            OpcodeFormat::Jump | OpcodeFormat::IllumEnd | OpcodeFormat::Call => {
                if let Some(lbl) = find_label(&labels, dst) {
                    let _ = write!(out, "L{lbl}");
                } else {
                    let _ = write!(out, "{dst:04x}");
                }
            }
            OpcodeFormat::JumpCond => {
                if let Some(lbl) = find_label(&labels, dst) {
                    let _ = write!(out, "L{lbl}, {rs1}");
                } else {
                    let _ = write!(out, "{dst:04x}, {rs1}");
                }
            }
            OpcodeFormat::IllumBegin | OpcodeFormat::SolarBegin => {
                if let Some(lbl) = find_label(&labels, dst) {
                    let _ = write!(out, "L{lbl}, {rs1}, {rs2}");
                } else {
                    let _ = write!(out, "{dst:04x}, {rs1}, {rs2}");
                }
            }
            OpcodeFormat::Texture => {
                if let Some(s) = prog.string_table.get(src2 as usize) {
                    let _ = write!(out, "{rd}, {rs1}, \"{s}\"");
                } else {
                    let _ = write!(out, "{rd}, {rs1}, str[{src2}]");
                }
                if flags == 1 {
                    out.push_str(" [filter_explicit]");
                } else if flags == 2 {
                    out.push_str(" [4point]");
                }
            }
            OpcodeFormat::Transform => {
                if let Some(s) = prog.string_table.get(src2 as usize) {
                    let _ = write!(out, "{rd}, {rs1}, \"{s}\"");
                } else {
                    let _ = write!(out, "{rd}, {rs1}, str[{src2}]");
                }
            }
            OpcodeFormat::Printf => {
                if let Some(s) = prog.string_table.get(src1 as usize) {
                    let _ = write!(out, "\"{s}\"");
                } else {
                    let _ = write!(out, "str[{src1}]");
                }
            }
            OpcodeFormat::VComp => {
                let _ = write!(out, "{rd}, {rs1}[{}]", flags & 0x3);
            }
            OpcodeFormat::VSetComp => {
                let _ = write!(out, "{rd}[{}], {rs1}", flags & 0x3);
            }
        }

        out.push('\n');
    }

    out
}
