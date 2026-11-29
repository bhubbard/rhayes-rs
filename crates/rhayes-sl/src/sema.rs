//! Semantic analysis and type-checking for the RenderMan Shading Language AST.

use crate::ast::{
    BinOp, Block, Expr, ExprKind, FunctionDecl, ShaderNode, SlType, Stmt, StorageClass, UnaryOp,
};
use crate::opcodes::ShaderType;

const BMASK_SURFACE: u8 = 1 << (ShaderType::Surface as u8);
const BMASK_LIGHT: u8 = 1 << (ShaderType::Light as u8);
const BMASK_DISPLACE: u8 = 1 << (ShaderType::Displacement as u8);
const BMASK_VOLUME: u8 = 1 << (ShaderType::Volume as u8);
const BMASK_ALL: u8 = BMASK_SURFACE | BMASK_LIGHT | BMASK_DISPLACE | BMASK_VOLUME;

#[derive(Debug, Clone)]
struct Symbol {
    name: String,
    ty: SlType,
    storage: StorageClass,
    is_output: bool,
    is_builtin: bool,
    is_writable: bool,
}

#[derive(Debug, Clone)]
struct FunctionSig {
    name: String,
    return_type: SlType,
    formal_types: Vec<SlType>,
}

struct BuiltinGlobal {
    name: &'static str,
    ty: SlType,
    writable: bool,
    shader_mask: u8,
}

const BUILTIN_GLOBALS: &[BuiltinGlobal] = &[
    BuiltinGlobal {
        name: "P",
        ty: SlType::Point,
        writable: true,
        shader_mask: BMASK_ALL,
    },
    BuiltinGlobal {
        name: "N",
        ty: SlType::Normal,
        writable: true,
        shader_mask: BMASK_SURFACE | BMASK_DISPLACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "Ng",
        ty: SlType::Normal,
        writable: false,
        shader_mask: BMASK_SURFACE | BMASK_DISPLACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "I",
        ty: SlType::Vector,
        writable: false,
        shader_mask: BMASK_SURFACE | BMASK_DISPLACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "E",
        ty: SlType::Point,
        writable: false,
        shader_mask: BMASK_ALL,
    },
    BuiltinGlobal {
        name: "Cs",
        ty: SlType::Color,
        writable: true,
        shader_mask: BMASK_SURFACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "Os",
        ty: SlType::Color,
        writable: true,
        shader_mask: BMASK_SURFACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "Ci",
        ty: SlType::Color,
        writable: true,
        shader_mask: BMASK_SURFACE | BMASK_LIGHT | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "Oi",
        ty: SlType::Color,
        writable: true,
        shader_mask: BMASK_SURFACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "s",
        ty: SlType::Float,
        writable: true,
        shader_mask: BMASK_SURFACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "t",
        ty: SlType::Float,
        writable: true,
        shader_mask: BMASK_SURFACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "u",
        ty: SlType::Float,
        writable: false,
        shader_mask: BMASK_SURFACE | BMASK_DISPLACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "v",
        ty: SlType::Float,
        writable: false,
        shader_mask: BMASK_SURFACE | BMASK_DISPLACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "du",
        ty: SlType::Float,
        writable: false,
        shader_mask: BMASK_SURFACE | BMASK_DISPLACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "dv",
        ty: SlType::Float,
        writable: false,
        shader_mask: BMASK_SURFACE | BMASK_DISPLACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "L",
        ty: SlType::Vector,
        writable: false,
        shader_mask: BMASK_SURFACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "Cl",
        ty: SlType::Color,
        writable: false,
        shader_mask: BMASK_SURFACE | BMASK_VOLUME,
    },
    BuiltinGlobal {
        name: "dPdu",
        ty: SlType::Vector,
        writable: false,
        shader_mask: BMASK_SURFACE | BMASK_DISPLACE,
    },
    BuiltinGlobal {
        name: "dPdv",
        ty: SlType::Vector,
        writable: false,
        shader_mask: BMASK_SURFACE | BMASK_DISPLACE,
    },
    // Light shader globals
    BuiltinGlobal {
        name: "Ps",
        ty: SlType::Point,
        writable: false,
        shader_mask: BMASK_LIGHT,
    },
    BuiltinGlobal {
        name: "Pw",
        ty: SlType::Point,
        writable: false,
        shader_mask: BMASK_LIGHT,
    },
    BuiltinGlobal {
        name: "N",
        ty: SlType::Normal,
        writable: false,
        shader_mask: BMASK_LIGHT,
    },
    BuiltinGlobal {
        name: "L",
        ty: SlType::Vector,
        writable: true,
        shader_mask: BMASK_LIGHT,
    },
    BuiltinGlobal {
        name: "Cl",
        ty: SlType::Color,
        writable: true,
        shader_mask: BMASK_LIGHT,
    },
    // Displacement extras
    BuiltinGlobal {
        name: "s",
        ty: SlType::Float,
        writable: false,
        shader_mask: BMASK_DISPLACE,
    },
    BuiltinGlobal {
        name: "t",
        ty: SlType::Float,
        writable: false,
        shader_mask: BMASK_DISPLACE,
    },
];

struct BuiltinFunc {
    name: &'static str,
    return_type: SlType,
    params: &'static [SlType],
    is_variadic: bool,
}

const BUILTIN_FUNCTIONS: &[BuiltinFunc] = &[
    // Math: 1-arg float -> float
    BuiltinFunc {
        name: "abs",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "ceil",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "floor",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "round",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "sqrt",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "exp",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "log",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "sign",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "sin",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "cos",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "tan",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "asin",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "acos",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "radians",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "degrees",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    // atan 1-arg and 2-arg
    BuiltinFunc {
        name: "atan",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "atan",
        return_type: SlType::Float,
        params: &[SlType::Float, SlType::Float],
        is_variadic: false,
    },
    // Math: 2-arg float -> float
    BuiltinFunc {
        name: "min",
        return_type: SlType::Float,
        params: &[SlType::Float, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "max",
        return_type: SlType::Float,
        params: &[SlType::Float, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "mod",
        return_type: SlType::Float,
        params: &[SlType::Float, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "pow",
        return_type: SlType::Float,
        params: &[SlType::Float, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "step",
        return_type: SlType::Float,
        params: &[SlType::Float, SlType::Float],
        is_variadic: false,
    },
    // Math: 3-arg float -> float
    BuiltinFunc {
        name: "clamp",
        return_type: SlType::Float,
        params: &[SlType::Float, SlType::Float, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "smoothstep",
        return_type: SlType::Float,
        params: &[SlType::Float, SlType::Float, SlType::Float],
        is_variadic: false,
    },
    // Mix overloads
    BuiltinFunc {
        name: "mix",
        return_type: SlType::Float,
        params: &[SlType::Float, SlType::Float, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "mix",
        return_type: SlType::Color,
        params: &[SlType::Color, SlType::Color, SlType::Float],
        is_variadic: false,
    },
    // Dot product overloads
    BuiltinFunc {
        name: "dot",
        return_type: SlType::Float,
        params: &[SlType::Vector, SlType::Vector],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "dot",
        return_type: SlType::Float,
        params: &[SlType::Normal, SlType::Normal],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "dot",
        return_type: SlType::Float,
        params: &[SlType::Vector, SlType::Normal],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "dot",
        return_type: SlType::Float,
        params: &[SlType::Normal, SlType::Vector],
        is_variadic: false,
    },
    // Geometric
    BuiltinFunc {
        name: "cross",
        return_type: SlType::Vector,
        params: &[SlType::Vector, SlType::Vector],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "length",
        return_type: SlType::Float,
        params: &[SlType::Vector],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "normalize",
        return_type: SlType::Vector,
        params: &[SlType::Vector],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "normalize",
        return_type: SlType::Normal,
        params: &[SlType::Normal],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "distance",
        return_type: SlType::Float,
        params: &[SlType::Point, SlType::Point],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "faceforward",
        return_type: SlType::Vector,
        params: &[SlType::Vector, SlType::Vector],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "faceforward",
        return_type: SlType::Normal,
        params: &[SlType::Normal, SlType::Vector],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "reflect",
        return_type: SlType::Vector,
        params: &[SlType::Vector, SlType::Vector],
        is_variadic: false,
    },
    // Component access
    BuiltinFunc {
        name: "xcomp",
        return_type: SlType::Float,
        params: &[SlType::Vector],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "ycomp",
        return_type: SlType::Float,
        params: &[SlType::Vector],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "zcomp",
        return_type: SlType::Float,
        params: &[SlType::Vector],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "xcomp",
        return_type: SlType::Float,
        params: &[SlType::Point],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "ycomp",
        return_type: SlType::Float,
        params: &[SlType::Point],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "zcomp",
        return_type: SlType::Float,
        params: &[SlType::Point],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "setxcomp",
        return_type: SlType::Void,
        params: &[SlType::Vector, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "setycomp",
        return_type: SlType::Void,
        params: &[SlType::Vector, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "setzcomp",
        return_type: SlType::Void,
        params: &[SlType::Vector, SlType::Float],
        is_variadic: false,
    },
    // Special geometric
    BuiltinFunc {
        name: "calculatenormal",
        return_type: SlType::Normal,
        params: &[SlType::Point],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "area",
        return_type: SlType::Float,
        params: &[SlType::Point],
        is_variadic: false,
    },
    // Color component access
    BuiltinFunc {
        name: "comp",
        return_type: SlType::Float,
        params: &[SlType::Color, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "setcomp",
        return_type: SlType::Void,
        params: &[SlType::Color, SlType::Float, SlType::Float],
        is_variadic: false,
    },
    // Illumination
    BuiltinFunc {
        name: "ambient",
        return_type: SlType::Color,
        params: &[],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "diffuse",
        return_type: SlType::Color,
        params: &[SlType::Normal],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "specular",
        return_type: SlType::Color,
        params: &[SlType::Normal, SlType::Vector, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "phong",
        return_type: SlType::Color,
        params: &[SlType::Normal, SlType::Vector, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "trace",
        return_type: SlType::Color,
        params: &[SlType::Point, SlType::Vector],
        is_variadic: false,
    },
    // Texture / shadow / environment
    BuiltinFunc {
        name: "texture",
        return_type: SlType::Color,
        params: &[SlType::String, SlType::Float, SlType::Float],
        is_variadic: true,
    },
    BuiltinFunc {
        name: "shadow",
        return_type: SlType::Float,
        params: &[SlType::String, SlType::Point],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "environment",
        return_type: SlType::Color,
        params: &[SlType::String, SlType::Vector],
        is_variadic: false,
    },
    // Noise
    BuiltinFunc {
        name: "noise",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "noise",
        return_type: SlType::Float,
        params: &[SlType::Float, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "noise",
        return_type: SlType::Float,
        params: &[SlType::Point],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "pnoise",
        return_type: SlType::Float,
        params: &[SlType::Float, SlType::Float],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "cellnoise",
        return_type: SlType::Float,
        params: &[SlType::Float],
        is_variadic: false,
    },
    // Transforms
    BuiltinFunc {
        name: "transform",
        return_type: SlType::Point,
        params: &[SlType::String, SlType::Point],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "transform",
        return_type: SlType::Point,
        params: &[SlType::String, SlType::String, SlType::Point],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "ntransform",
        return_type: SlType::Normal,
        params: &[SlType::String, SlType::Normal],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "ntransform",
        return_type: SlType::Normal,
        params: &[SlType::String, SlType::String, SlType::Normal],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "vtransform",
        return_type: SlType::Vector,
        params: &[SlType::String, SlType::Vector],
        is_variadic: false,
    },
    BuiltinFunc {
        name: "vtransform",
        return_type: SlType::Vector,
        params: &[SlType::String, SlType::String, SlType::Vector],
        is_variadic: false,
    },
    // Misc
    BuiltinFunc {
        name: "printf",
        return_type: SlType::Void,
        params: &[SlType::String],
        is_variadic: true,
    },
];

/// Returns `true` if `from` can implicitly promote to `to`.
pub const fn can_promote(from: SlType, to: SlType) -> bool {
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

fn resolve_binop_type(op: BinOp, left: SlType, right: SlType) -> SlType {
    match op {
        BinOp::Eq
        | BinOp::Ne
        | BinOp::Lt
        | BinOp::Gt
        | BinOp::Le
        | BinOp::Ge
        | BinOp::And
        | BinOp::Or => SlType::Float,
        BinOp::Dot => {
            if left.is_tuple() && right.is_tuple() {
                SlType::Float
            } else {
                SlType::Void
            }
        }
        BinOp::Cross => {
            if left.is_tuple() && right.is_tuple() {
                SlType::Vector
            } else {
                SlType::Void
            }
        }
        BinOp::Sub if left == SlType::Point && right == SlType::Point => SlType::Vector,
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
            if left == SlType::Float && right == SlType::Float {
                SlType::Float
            } else if left.is_tuple() && right.is_tuple() {
                left
            } else if (left == SlType::Float && right.is_tuple())
                || (left.is_tuple() && right == SlType::Float)
            {
                if left == SlType::Float { right } else { left }
            } else {
                SlType::Void
            }
        }
    }
}

fn resolve_builtin(name: &str, arg_types: &[SlType]) -> Option<&'static BuiltinFunc> {
    let mut best: Option<&'static BuiltinFunc> = None;
    let mut best_score = -1_i32;

    for bf in BUILTIN_FUNCTIONS {
        if bf.name != name {
            continue;
        }
        if bf.is_variadic {
            if arg_types.len() >= bf.params.len() {
                return Some(bf);
            }
            continue;
        }
        if bf.params.len() != arg_types.len() {
            continue;
        }
        let mut score = 0_i32;
        let mut ok = true;
        for (&arg_t, &param_t) in arg_types.iter().zip(bf.params) {
            if arg_t == param_t {
                score += 2;
            } else if can_promote(arg_t, param_t) {
                score += 1;
            } else {
                ok = false;
                break;
            }
        }
        if ok && score > best_score {
            best_score = score;
            best = Some(bf);
        }
    }

    best
}

/// Semantic analyzer for a parsed RSL shader AST.
pub struct Sema {
    symbols: Vec<Symbol>,
    scope_starts: Vec<usize>,
    shader_type: ShaderType,
    functions: Vec<FunctionSig>,
    current_return_type: SlType,
    in_loop: usize,
    in_illuminance: usize,
    errors: Vec<String>,
}

impl Sema {
    fn new(shader_type: ShaderType, functions: &[FunctionDecl]) -> Self {
        let fn_sigs = functions
            .iter()
            .map(|f| FunctionSig {
                name: f.name.clone(),
                return_type: f.return_type,
                formal_types: f.formals.iter().map(|p| p.ty).collect(),
            })
            .collect();

        Self {
            symbols: Vec::new(),
            scope_starts: Vec::new(),
            shader_type,
            functions: fn_sigs,
            current_return_type: SlType::Void,
            in_loop: 0,
            in_illuminance: 0,
            errors: Vec::new(),
        }
    }

    fn sema_error(&mut self, line: usize, msg: &str) {
        if self.errors.len() < 32 {
            self.errors.push(format!("line {line}: {msg}"));
        }
    }

    fn push_scope(&mut self) {
        self.scope_starts.push(self.symbols.len());
    }

    fn pop_scope(&mut self) {
        if let Some(start) = self.scope_starts.pop() {
            self.symbols.truncate(start);
        }
    }

    fn declare_symbol(&mut self, name: &str, ty: SlType, line: usize) -> Option<usize> {
        let scope_start = self.scope_starts.last().copied().unwrap_or(0);
        for sym in self.symbols[scope_start..].iter().rev() {
            if sym.name == name {
                self.sema_error(line, &format!("redeclaration of '{name}'"));
                return None;
            }
        }
        let idx = self.symbols.len();
        self.symbols.push(Symbol {
            name: name.to_string(),
            ty,
            storage: StorageClass::Default,
            is_output: false,
            is_builtin: false,
            is_writable: true,
        });
        Some(idx)
    }

    fn lookup_symbol(&self, name: &str) -> Option<&Symbol> {
        self.symbols.iter().rev().find(|s| s.name == name)
    }

    fn populate_builtins(&mut self) {
        let mask = 1_u8 << (self.shader_type as u8);
        for bg in BUILTIN_GLOBALS {
            if (bg.shader_mask & mask) == 0 {
                continue;
            }
            if self.lookup_symbol(bg.name).is_some() {
                continue;
            }
            if let Some(idx) = self.declare_symbol(bg.name, bg.ty, 0) {
                self.symbols[idx].is_builtin = true;
                self.symbols[idx].is_writable = bg.writable;
            }
        }
    }

    fn check_writable(&mut self, target: &Expr) {
        let name = match &target.kind {
            ExprKind::Ident(n) => Some(n.as_str()),
            ExprKind::ArrayAccess { array, .. } => match &array.kind {
                ExprKind::Ident(n) => Some(n.as_str()),
                _ => None,
            },
            _ => None,
        };
        let Some(name) = name else { return };
        if let Some(sym) = self.lookup_symbol(name)
            && sym.is_builtin
            && !sym.is_writable
        {
            self.sema_error(
                target.line,
                &format!("cannot write to read-only variable '{name}'"),
            );
        }
    }

    fn analyze_call(&mut self, line: usize, name: &str, args: &mut [Expr]) -> SlType {
        let arg_types: Vec<SlType> = args.iter_mut().map(|a| self.analyze_expr(a)).collect();

        if let Some(bf) = resolve_builtin(name, &arg_types) {
            return bf.return_type;
        }

        let mut best_ret: Option<SlType> = None;
        let mut best_score = -1_i32;
        for fn_sig in &self.functions {
            if fn_sig.name != name || fn_sig.formal_types.len() != arg_types.len() {
                continue;
            }
            let mut score = 0_i32;
            let mut ok = true;
            for (&arg_t, &formal_t) in arg_types.iter().zip(&fn_sig.formal_types) {
                if arg_t == formal_t {
                    score += 2;
                } else if can_promote(arg_t, formal_t) {
                    score += 1;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && score > best_score {
                best_score = score;
                best_ret = Some(fn_sig.return_type);
            }
        }

        if let Some(ret) = best_ret {
            return ret;
        }

        self.sema_error(
            line,
            &format!(
                "unknown function '{name}' with {} argument(s)",
                arg_types.len()
            ),
        );
        SlType::Float
    }

    fn analyze_expr(&mut self, expr: &mut Expr) -> SlType {
        let line = expr.line;
        let resolved = match &mut expr.kind {
            ExprKind::FloatLit(_) => SlType::Float,
            ExprKind::StringLit(_) => SlType::String,
            ExprKind::Ident(name) => {
                if let Some(sym) = self.lookup_symbol(name) {
                    sym.ty
                } else {
                    let msg = format!("undeclared variable '{name}'");
                    self.sema_error(line, &msg);
                    SlType::Float
                }
            }
            ExprKind::BinOp { op, left, right } => {
                let lt = self.analyze_expr(left);
                let rt = self.analyze_expr(right);
                let res = resolve_binop_type(*op, lt, rt);
                if res == SlType::Void {
                    self.sema_error(
                        line,
                        &format!(
                            "incompatible types in binary op: {} and {}",
                            lt.as_str(),
                            rt.as_str()
                        ),
                    );
                    SlType::Float
                } else {
                    res
                }
            }
            ExprKind::UnaryOp { op, operand } => {
                let ot = self.analyze_expr(operand);
                match op {
                    UnaryOp::Neg => {
                        if ot != SlType::Float && !ot.is_tuple() {
                            self.sema_error(line, &format!("cannot negate type {}", ot.as_str()));
                            SlType::Float
                        } else {
                            ot
                        }
                    }
                    UnaryOp::Not => SlType::Float,
                }
            }
            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                self.analyze_expr(cond);
                let tt = self.analyze_expr(then_expr);
                let et = self.analyze_expr(else_expr);
                if tt == et || can_promote(et, tt) {
                    tt
                } else if can_promote(tt, et) {
                    et
                } else {
                    self.sema_error(
                        line,
                        &format!(
                            "incompatible types in ternary: {} and {}",
                            tt.as_str(),
                            et.as_str()
                        ),
                    );
                    tt
                }
            }
            ExprKind::Typecast { ty, args, .. } => {
                for arg in args.iter_mut() {
                    self.analyze_expr(arg);
                }
                if args.len() != 1 && args.len() != 3 {
                    self.sema_error(
                        line,
                        &format!(
                            "type constructor '{}' requires 1 or 3 arguments, got {}",
                            ty.as_str(),
                            args.len()
                        ),
                    );
                }
                *ty
            }
            ExprKind::Call { name, args } => self.analyze_call(line, name, args),
            ExprKind::ArrayAccess { array, index } => {
                let at = self.analyze_expr(array);
                self.analyze_expr(index);
                if at.is_tuple() { SlType::Float } else { at }
            }
            ExprKind::CompAccess { operand, .. } => {
                let ot = self.analyze_expr(operand);
                if !ot.is_tuple() {
                    self.sema_error(
                        line,
                        &format!("component access requires tuple type, got {}", ot.as_str()),
                    );
                }
                SlType::Float
            }
        };

        expr.resolved_type = resolved;
        resolved
    }

    fn analyze_stmt(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::VarDecl {
                ty,
                storage,
                name,
                init,
                resolved_type,
                line,
                ..
            } => {
                if let Some(init_expr) = init {
                    let init_t = self.analyze_expr(init_expr);
                    if !can_promote(init_t, *ty) && init_t != SlType::Void {
                        self.sema_error(
                            *line,
                            &format!("cannot initialize {} with {}", ty.as_str(), init_t.as_str()),
                        );
                    }
                }
                if let Some(idx) = self.declare_symbol(name, *ty, *line) {
                    self.symbols[idx].storage = *storage;
                }
                *resolved_type = *ty;
            }
            Stmt::Assign {
                target,
                value,
                line,
            } => {
                let target_t = self.analyze_expr(target);
                let value_t = self.analyze_expr(value);
                self.check_writable(target);
                if !can_promote(value_t, target_t) && value_t != SlType::Void {
                    self.sema_error(
                        *line,
                        &format!(
                            "cannot assign {} to {}",
                            value_t.as_str(),
                            target_t.as_str()
                        ),
                    );
                }
            }
            Stmt::CompoundAssign {
                target,
                value,
                line,
                ..
            } => {
                let target_t = self.analyze_expr(target);
                let value_t = self.analyze_expr(value);
                self.check_writable(target);
                if !can_promote(value_t, target_t) && value_t != SlType::Void {
                    self.sema_error(*line, "incompatible types in compound assignment");
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                self.analyze_expr(cond);
                self.analyze_stmt(then_body);
                if let Some(eb) = else_body {
                    self.analyze_stmt(eb);
                }
            }
            Stmt::While { cond, body, .. } => {
                self.analyze_expr(cond);
                self.in_loop += 1;
                self.analyze_stmt(body);
                self.in_loop -= 1;
            }
            Stmt::For {
                init,
                cond,
                inc,
                body,
                ..
            } => {
                self.push_scope();
                for s in init.iter_mut() {
                    self.analyze_stmt(s);
                }
                if let Some(c) = cond {
                    self.analyze_expr(c);
                }
                self.in_loop += 1;
                self.analyze_stmt(body);
                self.in_loop -= 1;
                if let Some(i) = inc {
                    self.analyze_stmt(i);
                }
                self.pop_scope();
            }
            Stmt::Return { value, line } => {
                if let Some(val) = value {
                    let ret_t = self.analyze_expr(val);
                    if self.current_return_type != SlType::Void
                        && !can_promote(ret_t, self.current_return_type)
                    {
                        self.sema_error(
                            *line,
                            &format!(
                                "return type mismatch: expected {}, got {}",
                                self.current_return_type.as_str(),
                                ret_t.as_str()
                            ),
                        );
                    }
                }
            }
            Stmt::Break { line } => {
                if self.in_loop == 0 {
                    self.sema_error(*line, "'break' outside of loop");
                }
            }
            Stmt::Continue { line } => {
                if self.in_loop == 0 {
                    self.sema_error(*line, "'continue' outside of loop");
                }
            }
            Stmt::Block(block) => self.analyze_block(block),
            Stmt::Illuminance {
                position,
                normal,
                angle,
                body,
                line,
            } => {
                if !matches!(self.shader_type, ShaderType::Surface | ShaderType::Volume) {
                    self.sema_error(
                        *line,
                        "'illuminance' only allowed in surface/volume shaders",
                    );
                }
                self.analyze_expr(position);
                if let Some(n) = normal {
                    self.analyze_expr(n);
                }
                if let Some(a) = angle {
                    self.analyze_expr(a);
                }
                self.in_illuminance += 1;
                self.analyze_block(body);
                self.in_illuminance -= 1;
            }
            Stmt::Illuminate {
                position,
                axis,
                angle,
                body,
                line,
            } => {
                if self.shader_type != ShaderType::Light {
                    self.sema_error(*line, "'illuminate' only allowed in light shaders");
                }
                self.analyze_expr(position);
                if let Some(ax) = axis {
                    self.analyze_expr(ax);
                }
                if let Some(ang) = angle {
                    self.analyze_expr(ang);
                }
                self.analyze_block(body);
            }
            Stmt::Solar {
                axis,
                angle,
                body,
                line,
            } => {
                if self.shader_type != ShaderType::Light {
                    self.sema_error(*line, "'solar' only allowed in light shaders");
                }
                if let Some(ax) = axis {
                    self.analyze_expr(ax);
                }
                if let Some(ang) = angle {
                    self.analyze_expr(ang);
                }
                self.analyze_block(body);
            }
            Stmt::Expr(expr) => {
                self.analyze_expr(expr);
            }
        }
    }

    fn analyze_block(&mut self, block: &mut Block) {
        self.push_scope();
        for stmt in &mut block.stmts {
            self.analyze_stmt(stmt);
        }
        self.pop_scope();
    }

    fn analyze_function(&mut self, fn_decl: &mut FunctionDecl) {
        let saved_return = self.current_return_type;
        self.current_return_type = fn_decl.return_type;

        self.push_scope();
        for formal in &fn_decl.formals {
            self.declare_symbol(&formal.name, formal.ty, formal.line);
        }
        self.analyze_block(&mut fn_decl.body);
        self.pop_scope();

        self.current_return_type = saved_return;
    }
}

/// Run semantic analysis and type resolution on a parsed [`ShaderNode`].
///
/// Annotates expressions with resolved types in-place and returns all semantic errors if any.
pub fn analyze(shader: &mut ShaderNode) -> Result<(), Vec<String>> {
    let mut sema = Sema::new(shader.shader_type, &shader.functions);

    sema.push_scope();
    sema.populate_builtins();

    for param in &mut shader.params {
        if let Some(default_val) = &mut param.default_val {
            sema.analyze_expr(default_val);
        }
        if let Some(idx) = sema.declare_symbol(&param.name, param.ty, param.line) {
            sema.symbols[idx].storage = param.storage;
            sema.symbols[idx].is_output = param.is_output;
        }
    }

    for fn_decl in &mut shader.functions {
        sema.analyze_function(fn_decl);
    }

    sema.analyze_block(&mut shader.body);
    sema.pop_scope();

    if sema.errors.is_empty() {
        Ok(())
    } else {
        Err(sema.errors)
    }
}
