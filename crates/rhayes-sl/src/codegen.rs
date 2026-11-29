//! Bytecode code generator for type-checked RSL ASTs.

use crate::ast::{
    BinOp, Block, CompoundOp, Expr, ExprKind, FunctionDecl, ShaderNode, SlType, Stmt, UnaryOp,
};
use crate::opcodes::{
    MAX_PARAMS, Opcode, ParamType, R_CI, R_CL, R_CS, R_DPDU, R_DPDV, R_DU, R_DV, R_E, R_I, R_L,
    R_N, R_NG, R_OI, R_OS, R_P, R_PARAMS_START, R_PS, R_PW, R_S, R_T, R_U, R_V, encode, instr,
    instr_f,
};
use crate::vm::{ParamInfo, SLProgram};
use std::f32::consts::PI;

#[derive(Debug, Clone)]
struct CgSymbol {
    name: String,
    reg: u16,
}

#[derive(Debug, Clone, Copy)]
struct LoopContext {
    break_label: usize,
    continue_label: usize,
}

#[derive(Debug, Clone)]
struct FuncEntry {
    name: String,
    label: usize,
    return_reg: u16,
    return_type: SlType,
    formal_regs: Vec<u16>,
    formal_types: Vec<SlType>,
    formal_is_output: Vec<bool>,
}

const BUILTIN_REGS: &[(&str, u16)] = &[
    ("P", R_P),
    ("N", R_N),
    ("Ng", R_NG),
    ("I", R_I),
    ("E", R_E),
    ("Cs", R_CS),
    ("Os", R_OS),
    ("Ci", R_CI),
    ("Oi", R_OI),
    ("s", R_S),
    ("t", R_T),
    ("u", R_U),
    ("v", R_V),
    ("du", R_DU),
    ("dv", R_DV),
    ("L", R_L),
    ("Cl", R_CL),
    ("Pw", R_PW),
    ("Ps", R_PS),
    ("dPdu", R_DPDU),
    ("dPdv", R_DPDV),
];

const fn cg_can_promote(from: SlType, to: SlType) -> bool {
    if matches!(
        (from, to),
        (SlType::Void, SlType::Void)
            | (SlType::Float, SlType::Float)
            | (SlType::Color, SlType::Color)
            | (SlType::Point, SlType::Point)
            | (SlType::Vector, SlType::Vector)
            | (SlType::Normal, SlType::Normal)
            | (SlType::Matrix, SlType::Matrix)
            | (SlType::String, SlType::String)
    ) {
        return true;
    }
    if matches!(from, SlType::Float) && to.is_tuple() {
        return true;
    }
    from.is_tuple() && to.is_tuple()
}

fn eval_const_float(expr: &Expr) -> f32 {
    match &expr.kind {
        ExprKind::FloatLit(v) => *v,
        ExprKind::UnaryOp {
            op: UnaryOp::Neg,
            operand,
        } => -eval_const_float(operand),
        ExprKind::Call { name, args } if !args.is_empty() => {
            let arg = eval_const_float(&args[0]);
            if name == "radians" {
                arg * (PI / 180.0)
            } else if name == "degrees" {
                arg * (180.0 / PI)
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}

struct Codegen {
    code: Vec<u64>,
    consts: Vec<f32>,
    strings: Vec<String>,
    next_reg: u16,
    max_reg: u16,
    symbols: Vec<CgSymbol>,
    scope_starts: Vec<usize>,
    scope_regs: Vec<u16>,
    label_addrs: Vec<Option<usize>>,
    patches: Vec<(usize, usize)>, // (label_id, code_addr)
    loops: Vec<LoopContext>,
    funcs: Vec<FuncEntry>,
    current_func_return_reg: u16,
    current_func_return_type: SlType,
    string_params: Vec<(String, usize)>,
    errors: Vec<String>,
}

impl Codegen {
    fn new() -> Self {
        Self {
            code: Vec::new(),
            consts: Vec::new(),
            strings: Vec::new(),
            next_reg: R_PARAMS_START,
            max_reg: R_PARAMS_START,
            symbols: Vec::new(),
            scope_starts: Vec::new(),
            scope_regs: Vec::new(),
            label_addrs: Vec::new(),
            patches: Vec::new(),
            loops: Vec::new(),
            funcs: Vec::new(),
            current_func_return_reg: 0,
            current_func_return_type: SlType::Void,
            string_params: Vec::new(),
            errors: Vec::new(),
        }
    }

    fn cg_error(&mut self, line: usize, msg: &str) {
        if self.errors.len() < 32 {
            self.errors.push(format!("codegen line {line}: {msg}"));
        }
    }

    fn emit(&mut self, word: u64) {
        self.code.push(word);
    }

    fn label_new(&mut self) -> usize {
        let id = self.label_addrs.len();
        self.label_addrs.push(None);
        id
    }

    fn label_define(&mut self, label: usize) {
        if label < self.label_addrs.len() {
            self.label_addrs[label] = Some(self.code.len());
        }
    }

    fn emit_jump(&mut self, op: Opcode, label: usize, src1: u16) {
        self.emit_jump_full(op, label, src1, 0);
    }

    fn emit_jump_full(&mut self, op: Opcode, label: usize, src1: u16, src2: u16) {
        let addr = self.code.len();
        if let Some(Some(target)) = self.label_addrs.get(label) {
            self.emit(instr(op, *target as u16, src1, src2));
        } else {
            self.emit(instr(op, 0, src1, src2));
            self.patches.push((label, addr));
        }
    }

    fn resolve_jumps(&mut self) {
        for &(label, addr) in &self.patches {
            let Some(Some(target)) = self.label_addrs.get(label) else {
                continue;
            };
            let word = self.code[addr];
            let Some(op) = Opcode::from_u8(crate::opcodes::decode_op(word)) else {
                continue;
            };
            let flags = crate::opcodes::decode_flags(word);
            let src1 = crate::opcodes::decode_src1(word);
            let src2 = crate::opcodes::decode_src2(word);
            self.code[addr] = encode(op, flags, *target as u16, src1, src2);
        }
    }

    fn alloc_reg(&mut self, count: usize) -> u16 {
        let r = self.next_reg;
        self.next_reg = self.next_reg.saturating_add(count as u16);
        if self.next_reg > self.max_reg {
            self.max_reg = self.next_reg;
        }
        r
    }

    fn push_scope(&mut self) {
        self.scope_starts.push(self.symbols.len());
        self.scope_regs.push(self.next_reg);
    }

    fn pop_scope(&mut self) {
        if let Some(start) = self.scope_starts.pop() {
            self.symbols.truncate(start);
        }
        if let Some(reg) = self.scope_regs.pop() {
            self.next_reg = reg;
        }
    }

    fn declare(&mut self, name: &str, reg: u16) {
        self.symbols.push(CgSymbol {
            name: name.to_string(),
            reg,
        });
    }

    fn lookup(&self, name: &str) -> Option<u16> {
        self.symbols
            .iter()
            .rev()
            .find(|s| s.name == name)
            .map(|s| s.reg)
    }

    fn populate_builtins(&mut self) {
        for &(name, reg) in BUILTIN_REGS {
            self.declare(name, reg);
        }
    }

    #[expect(
        clippy::float_cmp,
        reason = "exact float equality matches C constant pool deduplication"
    )]
    fn add_const(&mut self, val: f32) -> u16 {
        for (i, &c) in self.consts.iter().enumerate() {
            if c == val {
                return i as u16;
            }
        }
        let idx = self.consts.len();
        self.consts.push(val);
        idx as u16
    }

    fn add_string(&mut self, s: &str) -> u16 {
        for (i, existing) in self.strings.iter().enumerate() {
            if existing == s {
                return i as u16;
            }
        }
        let idx = self.strings.len();
        self.strings.push(s.to_string());
        idx as u16
    }

    fn lookup_string_arg(&mut self, arg: Option<&Expr>) -> u16 {
        let Some(arg) = arg else { return 0 };
        match &arg.kind {
            ExprKind::StringLit(s) => self.add_string(s),
            ExprKind::Ident(name) if arg.resolved_type == SlType::String => {
                for (pname, idx) in &self.string_params {
                    if pname == name {
                        return *idx as u16;
                    }
                }
                0
            }
            _ => 0,
        }
    }

    fn emit_builtin_call(
        &mut self,
        line: usize,
        name: &str,
        args: &[Expr],
        resolved_type: SlType,
    ) -> u16 {
        let arg_regs: Vec<u16> = args.iter().map(|a| self.emit_expr(a)).collect();
        let nargs = args.len();

        // 1-arg float -> float
        if nargs == 1 && resolved_type == SlType::Float {
            let op = match name {
                "abs" => Some(Opcode::FAbs),
                "ceil" => Some(Opcode::FCeil),
                "floor" => Some(Opcode::FFloor),
                "round" => Some(Opcode::FRound),
                "sqrt" => Some(Opcode::FSqrt),
                "exp" => Some(Opcode::FExp),
                "log" => Some(Opcode::FLog),
                "sign" => Some(Opcode::FSign),
                "sin" => Some(Opcode::FSin),
                "cos" => Some(Opcode::FCos),
                "tan" => Some(Opcode::FTan),
                "asin" => Some(Opcode::FAsin),
                "acos" => Some(Opcode::FAcos),
                "atan" => Some(Opcode::FAtan),
                _ => None,
            };
            if let Some(op) = op {
                let dst = self.alloc_reg(1);
                self.emit(instr(op, dst, arg_regs[0], 0));
                return dst;
            }
            if name == "radians" {
                let dst = self.alloc_reg(1);
                let ci = self.add_const(PI / 180.0);
                let tmp = self.alloc_reg(1);
                self.emit(instr(Opcode::FConst, tmp, ci, 0));
                self.emit(instr(Opcode::FMul, dst, arg_regs[0], tmp));
                return dst;
            }
            if name == "degrees" {
                let dst = self.alloc_reg(1);
                let ci = self.add_const(180.0 / PI);
                let tmp = self.alloc_reg(1);
                self.emit(instr(Opcode::FConst, tmp, ci, 0));
                self.emit(instr(Opcode::FMul, dst, arg_regs[0], tmp));
                return dst;
            }
            if name == "length" {
                let dst = self.alloc_reg(1);
                self.emit(instr(Opcode::Length, dst, arg_regs[0], 0));
                return dst;
            }
            if name == "area" {
                let dst = self.alloc_reg(1);
                self.emit(instr(Opcode::Area, dst, arg_regs[0], 0));
                return dst;
            }
            if let Some(comp) = match name {
                "xcomp" => Some(0),
                "ycomp" => Some(1),
                "zcomp" => Some(2),
                _ => None,
            } {
                let dst = self.alloc_reg(1);
                self.emit(instr_f(Opcode::VComp, comp, dst, arg_regs[0], 0));
                return dst;
            }
            if name == "noise" {
                let dst = self.alloc_reg(1);
                if args[0].resolved_type.is_tuple() {
                    self.emit(instr(Opcode::Noise3, dst, arg_regs[0], 0));
                } else {
                    self.emit(instr(Opcode::Noise1, dst, arg_regs[0], 0));
                }
                return dst;
            }
            if name == "cellnoise" {
                let dst = self.alloc_reg(1);
                self.emit(instr(Opcode::CellNoise, dst, arg_regs[0], 0));
                return dst;
            }
        }

        // 1-arg tuple -> tuple
        if nargs == 1 && resolved_type.is_tuple() {
            if name == "normalize" {
                let dst = self.alloc_reg(3);
                self.emit(instr(Opcode::Normalize, dst, arg_regs[0], 0));
                return dst;
            }
            if name == "calculatenormal" {
                let dst = self.alloc_reg(3);
                self.emit(instr(Opcode::CalcNormal, dst, arg_regs[0], 0));
                return dst;
            }
        }

        // 2-arg float -> float
        if nargs == 2 && resolved_type == SlType::Float {
            let op = match name {
                "min" => Some(Opcode::FMin),
                "max" => Some(Opcode::FMax),
                "mod" => Some(Opcode::FMod),
                "pow" => Some(Opcode::FPow),
                "atan" => Some(Opcode::FAtan2),
                _ => None,
            };
            if let Some(op) = op {
                let dst = self.alloc_reg(1);
                self.emit(instr(op, dst, arg_regs[0], arg_regs[1]));
                return dst;
            }
            if name == "dot" {
                let dst = self.alloc_reg(1);
                self.emit(instr(Opcode::Dot, dst, arg_regs[0], arg_regs[1]));
                return dst;
            }
            if name == "distance" {
                let dst = self.alloc_reg(1);
                self.emit(instr(Opcode::Distance, dst, arg_regs[0], arg_regs[1]));
                return dst;
            }
            if name == "noise" {
                let dst = self.alloc_reg(1);
                self.emit(instr(Opcode::Noise2, dst, arg_regs[0], arg_regs[1]));
                return dst;
            }
            if name == "pnoise" {
                let dst = self.alloc_reg(1);
                self.emit(instr(Opcode::PNoise, dst, arg_regs[0], arg_regs[1]));
                return dst;
            }
            if name == "step" {
                let dst = self.alloc_reg(1);
                self.emit(instr(Opcode::FGe, dst, arg_regs[1], arg_regs[0]));
                return dst;
            }
            if name == "comp" {
                let dst = self.alloc_reg(1);
                self.emit(instr_f(Opcode::VComp, 0, dst, arg_regs[0], 0));
                return dst;
            }
        }

        // 2-arg tuple -> tuple
        if nargs == 2 && resolved_type.is_tuple() {
            let op = match name {
                "cross" => Some(Opcode::Cross),
                "faceforward" => Some(Opcode::Faceforward),
                "reflect" => Some(Opcode::Reflect),
                _ => None,
            };
            if let Some(op) = op {
                let dst = self.alloc_reg(3);
                self.emit(instr(op, dst, arg_regs[0], arg_regs[1]));
                return dst;
            }
        }

        // setxcomp/setycomp/setzcomp
        if nargs == 2
            && let Some(comp) = match name {
                "setxcomp" => Some(0),
                "setycomp" => Some(1),
                "setzcomp" => Some(2),
                _ => None,
            }
        {
            self.emit(instr_f(Opcode::VSetComp, comp, arg_regs[0], arg_regs[1], 0));
            return arg_regs[0];
        }

        if nargs == 3 && name == "setcomp" {
            self.emit(instr_f(Opcode::VSetComp, 0, arg_regs[0], arg_regs[2], 0));
            return arg_regs[0];
        }

        if nargs == 0 && name == "ambient" {
            let dst = self.alloc_reg(3);
            self.emit(instr(Opcode::Ambient, dst, 0, 0));
            return dst;
        }

        if nargs == 1 && name == "diffuse" {
            let dst = self.alloc_reg(3);
            self.emit(instr(Opcode::Diffuse, dst, arg_regs[0], 0));
            return dst;
        }

        if nargs == 3 && (name == "specular" || name == "phong") {
            let dst = self.alloc_reg(3);
            self.emit(instr(Opcode::Specular, dst, arg_regs[0], arg_regs[2]));
            return dst;
        }

        if nargs == 3 && name == "clamp" {
            let t1 = self.alloc_reg(1);
            let dst = self.alloc_reg(1);
            self.emit(instr(Opcode::FMin, t1, arg_regs[2], arg_regs[0]));
            self.emit(instr(Opcode::FMax, dst, arg_regs[1], t1));
            return dst;
        }

        if nargs == 3 && name == "smoothstep" {
            let t1 = self.alloc_reg(1);
            let t2 = self.alloc_reg(1);
            let t3 = self.alloc_reg(1);
            let t4 = self.alloc_reg(1);
            let c0 = self.add_const(0.0);
            let c1 = self.add_const(1.0);
            let c3 = self.add_const(3.0);
            let c2 = self.add_const(2.0);
            let r0 = self.alloc_reg(1);
            let r1 = self.alloc_reg(1);
            let r3 = self.alloc_reg(1);
            let r2 = self.alloc_reg(1);
            self.emit(instr(Opcode::FConst, r0, c0, 0));
            self.emit(instr(Opcode::FConst, r1, c1, 0));
            self.emit(instr(Opcode::FConst, r3, c3, 0));
            self.emit(instr(Opcode::FConst, r2, c2, 0));
            self.emit(instr(Opcode::FSub, t1, arg_regs[2], arg_regs[0]));
            self.emit(instr(Opcode::FSub, t2, arg_regs[1], arg_regs[0]));
            self.emit(instr(Opcode::FDiv, t3, t1, t2));
            self.emit(instr(Opcode::FMin, t4, r1, t3));
            self.emit(instr(Opcode::FMax, t4, r0, t4));
            self.emit(instr(Opcode::FMul, t1, r2, t4));
            self.emit(instr(Opcode::FSub, t2, r3, t1));
            self.emit(instr(Opcode::FMul, t3, t4, t4));
            self.emit(instr(Opcode::FMul, t3, t3, t2));
            return t3;
        }

        if nargs == 3 && name == "mix" {
            if resolved_type == SlType::Float {
                let c1 = self.add_const(1.0);
                let r1 = self.alloc_reg(1);
                let t1 = self.alloc_reg(1);
                let t2 = self.alloc_reg(1);
                let dst = self.alloc_reg(1);
                self.emit(instr(Opcode::FConst, r1, c1, 0));
                self.emit(instr(Opcode::FSub, t1, r1, arg_regs[2]));
                self.emit(instr(Opcode::FMul, t1, arg_regs[0], t1));
                self.emit(instr(Opcode::FMul, t2, arg_regs[1], arg_regs[2]));
                self.emit(instr(Opcode::FAdd, dst, t1, t2));
                return dst;
            }
            let c1 = self.add_const(1.0);
            let r1 = self.alloc_reg(1);
            let t1 = self.alloc_reg(1);
            let v1 = self.alloc_reg(3);
            let v2 = self.alloc_reg(3);
            let dst = self.alloc_reg(3);
            self.emit(instr(Opcode::FConst, r1, c1, 0));
            self.emit(instr(Opcode::FSub, t1, r1, arg_regs[2]));
            self.emit(instr(Opcode::VSMul, v1, arg_regs[0], t1));
            self.emit(instr(Opcode::VSMul, v2, arg_regs[1], arg_regs[2]));
            self.emit(instr(Opcode::VAdd, dst, v1, v2));
            return dst;
        }

        if name == "texture" && nargs >= 3 {
            let str_idx = self.lookup_string_arg(args.first());
            if nargs == 3 {
                let st = self.alloc_reg(2);
                self.emit(instr(Opcode::FMov, st, arg_regs[1], 0));
                self.emit(instr(Opcode::FMov, st + 1, arg_regs[2], 0));
                let dst = self.alloc_reg(3);
                self.emit(instr(Opcode::Texture, dst, st, str_idx));
                return dst;
            }
            if nargs == 9 {
                let coord = self.alloc_reg(8);
                for i in 0..8 {
                    self.emit(instr(Opcode::FMov, coord + i as u16, arg_regs[1 + i], 0));
                }
                let dst = self.alloc_reg(3);
                self.emit(instr_f(Opcode::Texture, 2, dst, coord, str_idx));
                return dst;
            }
            let mut blur_reg = None;
            let mut sblur_reg = None;
            let mut tblur_reg = None;
            let mut width_reg = None;
            let mut swidth_reg = None;
            let mut twidth_reg = None;

            let mut idx = 3;
            while idx + 1 < nargs {
                if let ExprKind::StringLit(key) = &args[idx].kind {
                    let val_reg = arg_regs[idx + 1];
                    match key.as_str() {
                        "blur" => blur_reg = Some(val_reg),
                        "sblur" => sblur_reg = Some(val_reg),
                        "tblur" => tblur_reg = Some(val_reg),
                        "width" => width_reg = Some(val_reg),
                        "swidth" => swidth_reg = Some(val_reg),
                        "twidth" => twidth_reg = Some(val_reg),
                        _ => {}
                    }
                }
                idx += 2;
            }

            let mut eff_du = self.alloc_reg(1);
            self.emit(instr(Opcode::FMov, eff_du, R_DU, 0));
            if let Some(wr) = swidth_reg.or(width_reg) {
                let t = self.alloc_reg(1);
                self.emit(instr(Opcode::FMul, t, eff_du, wr));
                eff_du = t;
            }
            if let Some(br) = sblur_reg.or(blur_reg) {
                let t = self.alloc_reg(1);
                self.emit(instr(Opcode::FAdd, t, eff_du, br));
                eff_du = t;
            }

            let mut eff_dv = self.alloc_reg(1);
            self.emit(instr(Opcode::FMov, eff_dv, R_DV, 0));
            if let Some(wr) = twidth_reg.or(width_reg) {
                let t = self.alloc_reg(1);
                self.emit(instr(Opcode::FMul, t, eff_dv, wr));
                eff_dv = t;
            }
            if let Some(br) = tblur_reg.or(blur_reg) {
                let t = self.alloc_reg(1);
                self.emit(instr(Opcode::FAdd, t, eff_dv, br));
                eff_dv = t;
            }

            let st4 = self.alloc_reg(4);
            self.emit(instr(Opcode::FMov, st4, arg_regs[1], 0));
            self.emit(instr(Opcode::FMov, st4 + 1, arg_regs[2], 0));
            self.emit(instr(Opcode::FMov, st4 + 2, eff_du, 0));
            self.emit(instr(Opcode::FMov, st4 + 3, eff_dv, 0));
            let dst = self.alloc_reg(3);
            self.emit(instr_f(Opcode::Texture, 1, dst, st4, str_idx));
            return dst;
        }

        if name == "shadow" && nargs == 2 {
            let str_idx = self.lookup_string_arg(args.first());
            let dst = self.alloc_reg(1);
            self.emit(instr(Opcode::Shadow, dst, arg_regs[1], str_idx));
            return dst;
        }

        if name == "environment" && nargs == 2 {
            let str_idx = if let Some(ExprKind::StringLit(s)) = args.first().map(|a| &a.kind) {
                self.add_string(s)
            } else {
                0
            };
            let dst = self.alloc_reg(3);
            self.emit(instr(Opcode::EnvMap, dst, arg_regs[1], str_idx));
            return dst;
        }

        if nargs == 2
            && let Some(op) = match name {
                "transform" => Some(Opcode::Transform),
                "ntransform" => Some(Opcode::NTransform),
                "vtransform" => Some(Opcode::VTransform),
                _ => None,
            }
        {
            let str_idx = if let Some(ExprKind::StringLit(s)) = args.first().map(|a| &a.kind) {
                self.add_string(s)
            } else {
                0
            };
            let dst = self.alloc_reg(3);
            self.emit(instr(op, dst, arg_regs[1], str_idx));
            return dst;
        }

        if nargs == 3
            && let Some((inv_op, fwd_op)) = match name {
                "transform" => Some((Opcode::TransformInv, Opcode::Transform)),
                "ntransform" => Some((Opcode::NTransformInv, Opcode::NTransform)),
                "vtransform" => Some((Opcode::VTransformInv, Opcode::VTransform)),
                _ => None,
            }
        {
            let from_idx = if let Some(ExprKind::StringLit(s)) = args.first().map(|a| &a.kind) {
                self.add_string(s)
            } else {
                0
            };
            let to_idx = if let Some(ExprKind::StringLit(s)) = args.get(1).map(|a| &a.kind) {
                self.add_string(s)
            } else {
                0
            };
            let tmp = self.alloc_reg(3);
            self.emit(instr(inv_op, tmp, arg_regs[2], from_idx));
            let dst = self.alloc_reg(3);
            self.emit(instr(fwd_op, dst, tmp, to_idx));
            return dst;
        }

        if nargs == 2 && name == "trace" {
            let dst = self.alloc_reg(3);
            let ci = self.add_const(0.0);
            self.emit(instr(Opcode::FConst, dst, ci, 0));
            self.emit(instr(Opcode::FConst, dst + 1, ci, 0));
            self.emit(instr(Opcode::FConst, dst + 2, ci, 0));
            return dst;
        }

        if name == "printf" && nargs >= 1 {
            let str_idx = arg_regs[0];
            let num_val_args = nargs - 1;
            let total_regs: usize = args[1..].iter().map(|a| a.resolved_type.reg_count()).sum();
            let base = if total_regs > 0 {
                let base = self.alloc_reg(total_regs);
                let mut pack = base;
                for (i, a) in args[1..].iter().enumerate() {
                    let nc = a.resolved_type.reg_count();
                    let mv = if nc == 1 { Opcode::FMov } else { Opcode::VMov };
                    self.emit(instr(mv, pack, arg_regs[1 + i], 0));
                    pack += nc as u16;
                }
                base
            } else {
                0
            };
            self.emit(instr(Opcode::Printf, base, str_idx, num_val_args as u16));
            return 0;
        }

        // User-defined function call (score-based overload resolution)
        let mut best_idx: Option<usize> = None;
        let mut best_score = -1_i32;
        for (i, fe) in self.funcs.iter().enumerate() {
            if fe.name != name || fe.formal_types.len() != nargs {
                continue;
            }
            let mut score = 0_i32;
            let mut ok = true;
            for (arg, &ft) in args.iter().zip(&fe.formal_types) {
                if arg.resolved_type == ft {
                    score += 2;
                } else if cg_can_promote(arg.resolved_type, ft) {
                    score += 1;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && score > best_score {
                best_score = score;
                best_idx = Some(i);
            }
        }

        if let Some(idx) = best_idx {
            let fe = self.funcs[idx].clone();
            for i in 0..fe.formal_regs.len() {
                let nc = fe.formal_types[i].reg_count();
                let mv = if nc == 3 { Opcode::VMov } else { Opcode::FMov };
                self.emit(instr(mv, fe.formal_regs[i], arg_regs[i], 0));
            }
            self.emit_jump(Opcode::Call, fe.label, 0);
            for i in 0..fe.formal_regs.len() {
                if !fe.formal_is_output[i] {
                    continue;
                }
                if let ExprKind::Ident(arg_name) = &args[i].kind
                    && let Some(target_reg) = self.lookup(arg_name)
                {
                    let nc = fe.formal_types[i].reg_count();
                    let mv = if nc == 3 { Opcode::VMov } else { Opcode::FMov };
                    self.emit(instr(mv, target_reg, fe.formal_regs[i], 0));
                }
            }
            let nc = fe.return_type.reg_count();
            let dst = self.alloc_reg(nc.max(1));
            if nc > 0 {
                let mv = if nc == 3 { Opcode::VMov } else { Opcode::FMov };
                self.emit(instr(mv, dst, fe.return_reg, 0));
            }
            return dst;
        }

        self.cg_error(line, &format!("unhandled function '{name}'"));
        self.alloc_reg(resolved_type.reg_count())
    }

    fn emit_expr(&mut self, expr: &Expr) -> u16 {
        let line = expr.line;
        match &expr.kind {
            ExprKind::FloatLit(val) => {
                let dst = self.alloc_reg(1);
                let ci = self.add_const(*val);
                self.emit(instr(Opcode::FConst, dst, ci, 0));
                dst
            }
            ExprKind::StringLit(s) => self.add_string(s),
            ExprKind::Ident(name) => {
                if let Some(reg) = self.lookup(name) {
                    reg
                } else {
                    self.cg_error(line, &format!("undeclared variable '{name}'"));
                    0
                }
            }
            ExprKind::BinOp { op, left, right } => {
                let lr = self.emit_expr(left);
                let rr = self.emit_expr(right);
                let lt = left.resolved_type;
                let rt = right.resolved_type;

                match op {
                    BinOp::Dot => {
                        let dst = self.alloc_reg(1);
                        self.emit(instr(Opcode::Dot, dst, lr, rr));
                        return dst;
                    }
                    BinOp::Cross => {
                        let dst = self.alloc_reg(3);
                        self.emit(instr(Opcode::Cross, dst, lr, rr));
                        return dst;
                    }
                    BinOp::Eq
                    | BinOp::Ne
                    | BinOp::Lt
                    | BinOp::Gt
                    | BinOp::Le
                    | BinOp::Ge
                    | BinOp::And
                    | BinOp::Or => {
                        let vop = match op {
                            BinOp::Eq => Opcode::FEq,
                            BinOp::Ne => Opcode::FNe,
                            BinOp::Lt => Opcode::FLt,
                            BinOp::Gt => Opcode::FGt,
                            BinOp::Le => Opcode::FLe,
                            BinOp::Ge => Opcode::FGe,
                            BinOp::And => Opcode::And,
                            BinOp::Or => Opcode::Or,
                            _ => unreachable!(),
                        };
                        let dst = self.alloc_reg(1);
                        self.emit(instr(vop, dst, lr, rr));
                        return dst;
                    }
                    _ => {}
                }

                let is_lt = lt.is_tuple();
                let is_rt = rt.is_tuple();

                if is_lt && is_rt {
                    let vop = match op {
                        BinOp::Sub => Opcode::VSub,
                        BinOp::Mul => Opcode::VMul,
                        BinOp::Div => Opcode::VDiv,
                        _ => Opcode::VAdd,
                    };
                    let dst = self.alloc_reg(3);
                    self.emit(instr(vop, dst, lr, rr));
                    dst
                } else if is_lt && rt == SlType::Float {
                    if *op == BinOp::Mul {
                        let dst = self.alloc_reg(3);
                        self.emit(instr(Opcode::VSMul, dst, lr, rr));
                        return dst;
                    }
                    if *op == BinOp::Div {
                        let dst = self.alloc_reg(3);
                        self.emit(instr(Opcode::VSDiv, dst, lr, rr));
                        return dst;
                    }
                    let promoted = self.alloc_reg(3);
                    self.emit(instr(Opcode::FTov, promoted, rr, 0));
                    let vop = if *op == BinOp::Add {
                        Opcode::VAdd
                    } else {
                        Opcode::VSub
                    };
                    let dst = self.alloc_reg(3);
                    self.emit(instr(vop, dst, lr, promoted));
                    dst
                } else if lt == SlType::Float && is_rt {
                    if *op == BinOp::Mul {
                        let dst = self.alloc_reg(3);
                        self.emit(instr(Opcode::VSMul, dst, rr, lr));
                        return dst;
                    }
                    let promoted = self.alloc_reg(3);
                    self.emit(instr(Opcode::FTov, promoted, lr, 0));
                    let vop = match op {
                        BinOp::Sub => Opcode::VSub,
                        BinOp::Div => Opcode::VDiv,
                        _ => Opcode::VAdd,
                    };
                    let dst = self.alloc_reg(3);
                    self.emit(instr(vop, dst, promoted, rr));
                    dst
                } else {
                    let vop = match op {
                        BinOp::Sub => Opcode::FSub,
                        BinOp::Mul => Opcode::FMul,
                        BinOp::Div => Opcode::FDiv,
                        _ => Opcode::FAdd,
                    };
                    let dst = self.alloc_reg(1);
                    self.emit(instr(vop, dst, lr, rr));
                    dst
                }
            }
            ExprKind::UnaryOp { op, operand } => {
                let operand_reg = self.emit_expr(operand);
                match op {
                    UnaryOp::Neg => {
                        if operand.resolved_type.is_tuple() {
                            let dst = self.alloc_reg(3);
                            self.emit(instr(Opcode::VNeg, dst, operand_reg, 0));
                            dst
                        } else {
                            let dst = self.alloc_reg(1);
                            self.emit(instr(Opcode::FNeg, dst, operand_reg, 0));
                            dst
                        }
                    }
                    UnaryOp::Not => {
                        let dst = self.alloc_reg(1);
                        self.emit(instr(Opcode::Not, dst, operand_reg, 0));
                        dst
                    }
                }
            }
            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                let cond_reg = self.emit_expr(cond);
                let result_nc = expr.resolved_type.reg_count();
                let result = self.alloc_reg(result_nc);

                let else_label = self.label_new();
                let end_label = self.label_new();
                self.emit_jump(Opcode::JumpIfNot, else_label, cond_reg);

                let then_reg = self.emit_expr(then_expr);
                let mov_op = if result_nc == 3 {
                    Opcode::VMov
                } else {
                    Opcode::FMov
                };
                self.emit(instr(mov_op, result, then_reg, 0));
                self.emit_jump(Opcode::Jump, end_label, 0);

                self.label_define(else_label);
                let else_reg = self.emit_expr(else_expr);
                self.emit(instr(mov_op, result, else_reg, 0));

                self.label_define(end_label);
                result
            }
            ExprKind::Typecast { ty, args, .. } => {
                if args.len() == 1 {
                    let src = self.emit_expr(&args[0]);
                    if ty.is_tuple() && args[0].resolved_type == SlType::Float {
                        let dst = self.alloc_reg(3);
                        self.emit(instr(Opcode::FTov, dst, src, 0));
                        return dst;
                    }
                    return src;
                }
                if args.len() == 3 && ty.is_tuple() {
                    let dst = self.alloc_reg(3);
                    let r0 = self.emit_expr(&args[0]);
                    let r1 = self.emit_expr(&args[1]);
                    let r2 = self.emit_expr(&args[2]);
                    self.emit(instr(Opcode::FMov, dst, r0, 0));
                    self.emit(instr(Opcode::FMov, dst + 1, r1, 0));
                    self.emit(instr(Opcode::FMov, dst + 2, r2, 0));
                    return dst;
                }
                args.first().map_or(0, |a| self.emit_expr(a))
            }
            ExprKind::Call { name, args } => {
                self.emit_builtin_call(line, name, args, expr.resolved_type)
            }
            ExprKind::CompAccess { component, operand } => {
                let op_reg = self.emit_expr(operand);
                let dst = self.alloc_reg(1);
                self.emit(instr_f(Opcode::VComp, *component, dst, op_reg, 0));
                dst
            }
            ExprKind::ArrayAccess { array, index } => {
                if array.resolved_type.is_tuple() {
                    let base = self.emit_expr(array);
                    let comp = if let ExprKind::FloatLit(v) = index.kind {
                        v as u8
                    } else {
                        0
                    };
                    let dst = self.alloc_reg(1);
                    self.emit(instr_f(Opcode::VComp, comp, dst, base, 0));
                    dst
                } else {
                    self.emit_expr(array)
                }
            }
        }
    }

    fn emit_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::VarDecl { ty, name, init, .. } => {
                let nc = ty.reg_count();
                let reg = self.alloc_reg(nc);
                self.declare(name, reg);
                if let Some(init_expr) = init {
                    let val = self.emit_expr(init_expr);
                    let init_type = init_expr.resolved_type;
                    if ty.is_tuple() && init_type == SlType::Float {
                        self.emit(instr(Opcode::FTov, reg, val, 0));
                    } else if ty.is_tuple() {
                        self.emit(instr(Opcode::VMov, reg, val, 0));
                    } else {
                        self.emit(instr(Opcode::FMov, reg, val, 0));
                    }
                }
            }
            Stmt::Assign { target, value, .. } => {
                let val = self.emit_expr(value);
                let target_type = target.resolved_type;
                let val_type = value.resolved_type;

                match &target.kind {
                    ExprKind::CompAccess { component, operand } => {
                        let op_reg = self.emit_expr(operand);
                        self.emit(instr_f(Opcode::VSetComp, *component, op_reg, val, 0));
                    }
                    ExprKind::ArrayAccess { array, index } => {
                        let base_reg = self.emit_expr(array);
                        let comp = if let ExprKind::FloatLit(v) = index.kind {
                            v as u8
                        } else {
                            0
                        };
                        self.emit(instr_f(Opcode::VSetComp, comp, base_reg, val, 0));
                    }
                    ExprKind::Ident(name) => {
                        let Some(target_reg) = self.lookup(name) else {
                            return;
                        };
                        if target_type.is_tuple() && val_type == SlType::Float {
                            self.emit(instr(Opcode::FTov, target_reg, val, 0));
                        } else if target_type.is_tuple() {
                            self.emit(instr(Opcode::VMov, target_reg, val, 0));
                        } else {
                            self.emit(instr(Opcode::FMov, target_reg, val, 0));
                        }
                    }
                    _ => {}
                }
            }
            Stmt::CompoundAssign {
                op, target, value, ..
            } => {
                let val = self.emit_expr(value);
                let target_type = target.resolved_type;
                let mut val_type = value.resolved_type;

                if let ExprKind::ArrayAccess { array, index } = &target.kind {
                    let base_reg = self.emit_expr(array);
                    let comp = if let ExprKind::FloatLit(v) = index.kind {
                        v as u8
                    } else {
                        0
                    };
                    let cur = self.alloc_reg(1);
                    self.emit(instr_f(Opcode::VComp, comp, cur, base_reg, 0));
                    let fop = match op {
                        CompoundOp::Add => Opcode::FAdd,
                        CompoundOp::Sub => Opcode::FSub,
                        CompoundOp::Mul => Opcode::FMul,
                        CompoundOp::Div => Opcode::FDiv,
                    };
                    self.emit(instr(fop, cur, cur, val));
                    self.emit(instr_f(Opcode::VSetComp, comp, base_reg, cur, 0));
                    return;
                }

                let ExprKind::Ident(name) = &target.kind else {
                    return;
                };
                let Some(target_reg) = self.lookup(name) else {
                    return;
                };

                let mut effective_val = val;
                if target_type.is_tuple() && val_type == SlType::Float {
                    effective_val = self.alloc_reg(3);
                    self.emit(instr(Opcode::FTov, effective_val, val, 0));
                    val_type = target_type;
                }

                if target_type.is_tuple() && val_type.is_tuple() {
                    let vop = match op {
                        CompoundOp::Add => Opcode::VAdd,
                        CompoundOp::Sub => Opcode::VSub,
                        CompoundOp::Mul => Opcode::VMul,
                        CompoundOp::Div => Opcode::VDiv,
                    };
                    self.emit(instr(vop, target_reg, target_reg, effective_val));
                } else {
                    let fop = match op {
                        CompoundOp::Add => Opcode::FAdd,
                        CompoundOp::Sub => Opcode::FSub,
                        CompoundOp::Mul => Opcode::FMul,
                        CompoundOp::Div => Opcode::FDiv,
                    };
                    self.emit(instr(fop, target_reg, target_reg, effective_val));
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                let cond_reg = self.emit_expr(cond);
                if let Some(eb) = else_body {
                    let else_label = self.label_new();
                    let end_label = self.label_new();
                    self.emit_jump(Opcode::JumpIfNot, else_label, cond_reg);
                    self.emit_stmt(then_body);
                    self.emit_jump(Opcode::Jump, end_label, 0);
                    self.label_define(else_label);
                    self.emit_stmt(eb);
                    self.label_define(end_label);
                } else {
                    let end_label = self.label_new();
                    self.emit_jump(Opcode::JumpIfNot, end_label, cond_reg);
                    self.emit_stmt(then_body);
                    self.label_define(end_label);
                }
            }
            Stmt::While { cond, body, .. } => {
                let loop_label = self.label_new();
                let end_label = self.label_new();
                self.loops.push(LoopContext {
                    break_label: end_label,
                    continue_label: loop_label,
                });
                self.label_define(loop_label);
                let cond_reg = self.emit_expr(cond);
                self.emit_jump(Opcode::JumpIfNot, end_label, cond_reg);
                self.emit_stmt(body);
                self.emit_jump(Opcode::Jump, loop_label, 0);
                self.label_define(end_label);
                self.loops.pop();
            }
            Stmt::For {
                init,
                cond,
                inc,
                body,
                ..
            } => {
                let loop_label = self.label_new();
                let end_label = self.label_new();
                let cont_label = self.label_new();
                self.push_scope();
                for s in init {
                    self.emit_stmt(s);
                }
                self.loops.push(LoopContext {
                    break_label: end_label,
                    continue_label: cont_label,
                });
                self.label_define(loop_label);
                if let Some(c) = cond {
                    let cond_reg = self.emit_expr(c);
                    self.emit_jump(Opcode::JumpIfNot, end_label, cond_reg);
                }
                self.emit_stmt(body);
                self.label_define(cont_label);
                if let Some(i) = inc {
                    self.emit_stmt(i);
                }
                self.emit_jump(Opcode::Jump, loop_label, 0);
                self.label_define(end_label);
                self.loops.pop();
                self.pop_scope();
            }
            Stmt::Break { .. } => {
                if let Some(lctx) = self.loops.last().copied() {
                    self.emit_jump(Opcode::Jump, lctx.break_label, 0);
                }
            }
            Stmt::Continue { .. } => {
                if let Some(lctx) = self.loops.last().copied() {
                    self.emit_jump(Opcode::Jump, lctx.continue_label, 0);
                }
            }
            Stmt::Return { value, .. } => {
                if let Some(val_expr) = value {
                    let val = self.emit_expr(val_expr);
                    let ret_reg = self.current_func_return_reg;
                    let mov_op = if self.current_func_return_type.reg_count() == 3 {
                        Opcode::VMov
                    } else {
                        Opcode::FMov
                    };
                    self.emit(instr(mov_op, ret_reg, val, 0));
                }
                self.emit(instr(Opcode::Ret, 0, 0, 0));
            }
            Stmt::Block(block) => self.emit_block(block),
            Stmt::Illuminance {
                position,
                normal,
                body,
                ..
            } => {
                let after_end = self.label_new();
                let body_start_label = self.label_new();
                let pos_reg = self.emit_expr(position);
                let norm_reg = normal.as_ref().map_or(R_N, |n| self.emit_expr(n));
                self.emit_jump_full(Opcode::IlluminanceBegin, after_end, pos_reg, norm_reg);
                self.label_define(body_start_label);
                self.emit_block(body);
                self.emit_jump(Opcode::IlluminanceEnd, body_start_label, 0);
                self.label_define(after_end);
            }
            Stmt::Illuminate {
                position,
                axis,
                angle,
                body,
                ..
            } => {
                let after_end = self.label_new();
                let body_start_label = self.label_new();
                let pos_reg = self.emit_expr(position);
                if let (Some(axis_expr), Some(angle_expr)) = (axis, angle) {
                    let axis_reg = self.emit_expr(axis_expr);
                    let angle_reg = self.emit_expr(angle_expr);
                    let tmp_l = self.alloc_reg(3);
                    self.emit(instr(Opcode::VSub, tmp_l, R_PS, pos_reg));
                    let tmp_ln = self.alloc_reg(3);
                    self.emit(instr(Opcode::Normalize, tmp_ln, tmp_l, 0));
                    let tmp_cos = self.alloc_reg(1);
                    self.emit(instr(Opcode::Dot, tmp_cos, tmp_ln, axis_reg));
                    let tmp_angle = self.alloc_reg(1);
                    self.emit(instr(Opcode::FAcos, tmp_angle, tmp_cos, 0));
                    let tmp_cmp = self.alloc_reg(1);
                    self.emit(instr(Opcode::FGt, tmp_cmp, tmp_angle, angle_reg));
                    self.emit_jump(Opcode::JumpIf, after_end, tmp_cmp);
                }
                self.emit_jump(Opcode::IlluminateBegin, after_end, pos_reg);
                self.label_define(body_start_label);
                self.emit_block(body);
                self.emit_jump(Opcode::IlluminateEnd, body_start_label, 0);
                self.label_define(after_end);
            }
            Stmt::Solar {
                axis, angle, body, ..
            } => {
                let after_end = self.label_new();
                let body_start_label = self.label_new();
                let axis_reg = if let Some(axis_expr) = axis {
                    let reg = self.emit_expr(axis_expr);
                    let angle_is_zero = matches!(
                        angle,
                        Some(Expr { kind: ExprKind::FloatLit(v), .. }) if *v <= 0.0
                    );
                    if let Some(angle_expr) = angle
                        && !angle_is_zero
                    {
                        let angle_reg = self.emit_expr(angle_expr);
                        let tmp_ln = self.alloc_reg(3);
                        self.emit(instr(Opcode::Normalize, tmp_ln, R_PS, 0));
                        let neg_axis = self.alloc_reg(3);
                        self.emit(instr(Opcode::VNeg, neg_axis, reg, 0));
                        let tmp_cos = self.alloc_reg(1);
                        self.emit(instr(Opcode::Dot, tmp_cos, tmp_ln, neg_axis));
                        let tmp_angle = self.alloc_reg(1);
                        self.emit(instr(Opcode::FAcos, tmp_angle, tmp_cos, 0));
                        let tmp_cmp = self.alloc_reg(1);
                        self.emit(instr(Opcode::FGt, tmp_cmp, tmp_angle, angle_reg));
                        self.emit_jump(Opcode::JumpIf, after_end, tmp_cmp);
                    }
                    reg
                } else {
                    0
                };
                self.emit_jump(Opcode::SolarBegin, after_end, axis_reg);
                self.label_define(body_start_label);
                self.emit_block(body);
                self.emit_jump(Opcode::SolarEnd, body_start_label, 0);
                self.label_define(after_end);
            }
            Stmt::Expr(expr) => {
                self.emit_expr(expr);
            }
        }
    }

    fn emit_block(&mut self, block: &Block) {
        self.push_scope();
        for stmt in &block.stmts {
            self.emit_stmt(stmt);
        }
        self.pop_scope();
    }

    fn emit_function(&mut self, fn_decl: &FunctionDecl) {
        let label = self.label_new();
        let ret_nc = fn_decl.return_type.reg_count().max(1);
        let return_reg = self.alloc_reg(ret_nc);

        let mut formal_regs = Vec::with_capacity(fn_decl.formals.len());
        let mut formal_types = Vec::with_capacity(fn_decl.formals.len());
        let mut formal_is_output = Vec::with_capacity(fn_decl.formals.len());

        for f in &fn_decl.formals {
            let reg = self.alloc_reg(f.ty.reg_count());
            formal_regs.push(reg);
            formal_types.push(f.ty);
            formal_is_output.push(f.is_output);
        }

        self.funcs.push(FuncEntry {
            name: fn_decl.name.clone(),
            label,
            return_reg,
            return_type: fn_decl.return_type,
            formal_regs: formal_regs.clone(),
            formal_types,
            formal_is_output,
        });

        self.label_define(label);
        self.push_scope();

        for (i, f) in fn_decl.formals.iter().enumerate() {
            self.declare(&f.name, formal_regs[i]);
        }

        let saved_ret_reg = self.current_func_return_reg;
        let saved_ret_type = self.current_func_return_type;
        self.current_func_return_reg = return_reg;
        self.current_func_return_type = fn_decl.return_type;

        self.emit_block(&fn_decl.body);
        self.emit(instr(Opcode::Ret, 0, 0, 0));

        self.current_func_return_reg = saved_ret_reg;
        self.current_func_return_type = saved_ret_type;
        self.pop_scope();
    }
}

/// Compile a type-checked [`ShaderNode`] AST into an [`SLProgram`].
pub fn generate(shader: &ShaderNode) -> Result<SLProgram, Vec<String>> {
    let mut cg = Codegen::new();
    cg.push_scope();
    cg.populate_builtins();

    let mut params = Vec::new();
    let mut default_values = Vec::new();
    let mut default_offsets = Vec::new();

    for p in &shader.params {
        if params.len() >= MAX_PARAMS {
            break;
        }
        let nc = p.ty.reg_count();
        let reg = cg.alloc_reg(nc);
        let ptype = p.ty.to_param_type();

        let offset = default_values.len();
        default_offsets.push(offset);

        let (default_idx, num_components) = if p.ty == SlType::String {
            let str_idx = match &p.default_val {
                Some(Expr {
                    kind: ExprKind::StringLit(s),
                    ..
                }) => cg.add_string(s) as usize,
                _ => cg.add_string("") as usize,
            };
            cg.string_params.push((p.name.clone(), str_idx));
            (str_idx, 0)
        } else {
            if let Some(def) = &p.default_val {
                if let ExprKind::Typecast { args, .. } = &def.kind
                    && nc == 3
                {
                    if args.len() == 3 {
                        default_values.push(eval_const_float(&args[0]));
                        default_values.push(eval_const_float(&args[1]));
                        default_values.push(eval_const_float(&args[2]));
                    } else if args.len() == 1 {
                        let v = eval_const_float(&args[0]);
                        default_values.extend([v, v, v]);
                    } else {
                        default_values.extend(std::iter::repeat_n(0.0, nc));
                    }
                } else {
                    let v = eval_const_float(def);
                    default_values.extend(std::iter::repeat_n(v, nc));
                }
            } else {
                default_values.extend(std::iter::repeat_n(0.0, nc));
            }
            (0, nc)
        };

        params.push(ParamInfo {
            name: p.name.clone(),
            ty: ptype,
            reg: reg as usize,
            default_idx,
            num_components,
        });
        cg.declare(&p.name, reg);
    }

    // Place parameter defaults first in constant pool before code emission.
    cg.consts.extend(default_values);
    for (p, &off) in params.iter_mut().zip(&default_offsets) {
        if p.ty != ParamType::String {
            p.default_idx = off;
        }
    }

    if !shader.functions.is_empty() {
        let body_label = cg.label_new();
        cg.emit_jump(Opcode::Jump, body_label, 0);
        for fn_decl in &shader.functions {
            cg.emit_function(fn_decl);
        }
        if cg.max_reg > cg.next_reg {
            cg.next_reg = cg.max_reg;
        }
        cg.label_define(body_label);
    }

    cg.emit_block(&shader.body);
    cg.emit(instr(Opcode::Halt, 0, 0, 0));
    cg.resolve_jumps();
    cg.pop_scope();

    if !cg.errors.is_empty() {
        return Err(cg.errors);
    }

    Ok(SLProgram {
        code: cg.code,
        const_pool: cg.consts,
        string_table: cg.strings,
        num_regs: cg.max_reg as usize,
        shader_type: shader.shader_type,
        shader_name: shader.name.clone(),
        params,
    })
}
