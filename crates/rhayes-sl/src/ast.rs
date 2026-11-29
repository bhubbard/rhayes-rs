//! Abstract syntax tree (AST) types for the RenderMan Shading Language.

use crate::opcodes::{ParamType, ShaderType};
use std::fmt;

/// RSL data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SlType {
    /// `void` (used only for function return types).
    #[default]
    Void,
    /// Scalar `float`.
    Float,
    /// 3-channel RGB `color`.
    Color,
    /// 3D `point`.
    Point,
    /// 3D `vector`.
    Vector,
    /// 3D `normal`.
    Normal,
    /// 4x4 `matrix`.
    Matrix,
    /// `string`.
    String,
}

impl SlType {
    /// Human-readable RSL type name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Void => "void",
            Self::Float => "float",
            Self::Color => "color",
            Self::Point => "point",
            Self::Vector => "vector",
            Self::Normal => "normal",
            Self::Matrix => "matrix",
            Self::String => "string",
        }
    }

    /// Returns `true` for 3-component tuple types (`color`, `point`, `vector`, `normal`).
    #[inline]
    pub const fn is_tuple(self) -> bool {
        matches!(
            self,
            Self::Color | Self::Point | Self::Vector | Self::Normal
        )
    }

    /// Number of scalar VM register slots occupied by this type.
    #[inline]
    pub const fn reg_count(self) -> usize {
        if self.is_tuple() { 3 } else { 1 }
    }

    /// Convert to `.slo` [`ParamType`].
    pub const fn to_param_type(self) -> ParamType {
        match self {
            Self::Color => ParamType::Color,
            Self::Point => ParamType::Point,
            Self::Vector => ParamType::Vector,
            Self::Normal => ParamType::Normal,
            Self::Matrix => ParamType::Matrix,
            Self::String => ParamType::String,
            Self::Float | Self::Void => ParamType::Float,
        }
    }
}

impl fmt::Display for SlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Variable/parameter storage class qualifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StorageClass {
    /// Unqualified (context-dependent default).
    #[default]
    Default,
    /// `uniform` storage qualifier.
    Uniform,
    /// `varying` storage qualifier.
    Varying,
}

/// Binary expression operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// `/`
    Div,
    /// `.` (dot product)
    Dot,
    /// `^` (cross product)
    Cross,
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `>`
    Gt,
    /// `<=`
    Le,
    /// `>=`
    Ge,
    /// `&&`
    And,
    /// `||`
    Or,
}

/// Unary expression operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// `-` (arithmetic negation)
    Neg,
    /// `!` (logical not)
    Not,
}

/// Compound assignment operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompoundOp {
    /// `+=`
    Add,
    /// `-=`
    Sub,
    /// `*=`
    Mul,
    /// `/=`
    Div,
}

/// Top-level parsed shader AST.
#[derive(Debug, Clone)]
pub struct ShaderNode {
    /// Shader kind (`surface`, `light`, `displacement`, `volume`).
    pub shader_type: ShaderType,
    /// Shader identifier name.
    pub name: String,
    /// Shader parameter list.
    pub params: Vec<ParamDecl>,
    /// Shader body block.
    pub body: Block,
    /// User-defined helper functions preceding the shader definition.
    pub functions: Vec<FunctionDecl>,
    /// Source line number.
    pub line: usize,
}

/// User-defined helper function declaration.
#[derive(Debug, Clone)]
pub struct FunctionDecl {
    /// Return type.
    pub return_type: SlType,
    /// Function identifier name.
    pub name: String,
    /// Formal parameter list.
    pub formals: Vec<FormalParam>,
    /// Function body block.
    pub body: Block,
    /// Source line number.
    pub line: usize,
}

/// Shader parameter declaration with optional default value.
#[derive(Debug, Clone)]
pub struct ParamDecl {
    /// Parameter type.
    pub ty: SlType,
    /// Storage qualifier.
    pub storage: StorageClass,
    /// Whether `output` qualifier was present.
    pub is_output: bool,
    /// Parameter name.
    pub name: String,
    /// Optional default value expression.
    pub default_val: Option<Expr>,
    /// Optional coordinate space string.
    pub space: String,
    /// Fixed array size (`0` if scalar/non-array).
    pub array_size: usize,
    /// Source line number.
    pub line: usize,
}

/// Function formal parameter declaration.
#[derive(Debug, Clone)]
pub struct FormalParam {
    /// Parameter type.
    pub ty: SlType,
    /// Storage qualifier.
    pub storage: StorageClass,
    /// Whether `output` qualifier was present.
    pub is_output: bool,
    /// Formal parameter name.
    pub name: String,
    /// Source line number.
    pub line: usize,
}

/// Brace-delimited statement block `{ ... }`.
#[derive(Debug, Clone, Default)]
pub struct Block {
    /// Statements in source order.
    pub stmts: Vec<Stmt>,
    /// Source line number of opening `{`.
    pub line: usize,
}

/// AST statement node.
#[derive(Debug, Clone)]
pub enum Stmt {
    /// Local variable declaration (`type name [= init];`).
    VarDecl {
        /// Variable type.
        ty: SlType,
        /// Storage qualifier.
        storage: StorageClass,
        /// Variable name.
        name: String,
        /// Optional initializer expression.
        init: Option<Expr>,
        /// Optional coordinate space string.
        space: String,
        /// Fixed array size (`0` if non-array).
        array_size: usize,
        /// Resolved type populated by semantic analysis.
        resolved_type: SlType,
        /// Source line number.
        line: usize,
    },
    /// Nested `{ ... }` block.
    Block(Block),
    /// Assignment statement (`target = value;`).
    Assign {
        /// Left-hand side target.
        target: Expr,
        /// Right-hand side expression.
        value: Expr,
        /// Source line number.
        line: usize,
    },
    /// Compound assignment statement (`target += value;`, etc.).
    CompoundAssign {
        /// Compound operator.
        op: CompoundOp,
        /// Left-hand side target.
        target: Expr,
        /// Right-hand side expression.
        value: Expr,
        /// Source line number.
        line: usize,
    },
    /// Conditional statement (`if (cond) then_body [else else_body]`).
    If {
        /// Condition expression.
        cond: Expr,
        /// True branch statement.
        then_body: Box<Stmt>,
        /// Optional false branch statement.
        else_body: Option<Box<Stmt>>,
        /// Source line number.
        line: usize,
    },
    /// `while (cond) body` loop.
    While {
        /// Loop condition.
        cond: Expr,
        /// Loop body statement.
        body: Box<Stmt>,
        /// Source line number.
        line: usize,
    },
    /// `for (init; cond; inc) body` loop.
    For {
        /// Initializer statements (variable declarations or assignment/expr).
        init: Vec<Stmt>,
        /// Condition expression.
        cond: Option<Expr>,
        /// Increment statement.
        inc: Option<Box<Stmt>>,
        /// Loop body statement.
        body: Box<Stmt>,
        /// Source line number.
        line: usize,
    },
    /// `return [value];` statement.
    Return {
        /// Optional return expression.
        value: Option<Expr>,
        /// Source line number.
        line: usize,
    },
    /// `break;` statement.
    Break {
        /// Source line number.
        line: usize,
    },
    /// `continue;` statement.
    Continue {
        /// Source line number.
        line: usize,
    },
    /// `illuminance(position [, normal [, angle]]) { ... }` loop.
    Illuminance {
        /// Surface position expression.
        position: Expr,
        /// Optional normal/axis expression.
        normal: Option<Expr>,
        /// Optional cone angle expression.
        angle: Option<Expr>,
        /// Loop body block.
        body: Block,
        /// Source line number.
        line: usize,
    },
    /// `illuminate(position [, axis, angle]) { ... }` block.
    Illuminate {
        /// Light origin expression.
        position: Expr,
        /// Optional spotlight axis expression.
        axis: Option<Expr>,
        /// Optional spotlight cone angle expression.
        angle: Option<Expr>,
        /// Block body.
        body: Block,
        /// Source line number.
        line: usize,
    },
    /// `solar([axis [, angle]]) { ... }` block.
    Solar {
        /// Optional direction axis expression.
        axis: Option<Expr>,
        /// Optional cone angle expression.
        angle: Option<Expr>,
        /// Block body.
        body: Block,
        /// Source line number.
        line: usize,
    },
    /// Expression evaluated for side effects.
    Expr(Expr),
}

/// AST expression node with source line and resolved type.
#[derive(Debug, Clone)]
pub struct Expr {
    /// Expression variant.
    pub kind: ExprKind,
    /// Source line number.
    pub line: usize,
    /// Type assigned during semantic analysis.
    pub resolved_type: SlType,
}

impl Expr {
    /// Construct a new unresolved expression node.
    pub fn new(kind: ExprKind, line: usize) -> Self {
        Self {
            kind,
            line,
            resolved_type: SlType::Void,
        }
    }
}

/// Expression node variants.
#[derive(Debug, Clone)]
pub enum ExprKind {
    /// Floating-point or integer literal.
    FloatLit(f32),
    /// Quoted string literal.
    StringLit(String),
    /// Variable identifier reference.
    Ident(String),
    /// Binary operation.
    BinOp {
        /// Operator.
        op: BinOp,
        /// Left operand.
        left: Box<Expr>,
        /// Right operand.
        right: Box<Expr>,
    },
    /// Unary operation.
    UnaryOp {
        /// Operator.
        op: UnaryOp,
        /// Operand expression.
        operand: Box<Expr>,
    },
    /// Ternary conditional expression (`cond ? then_expr : else_expr`).
    Ternary {
        /// Condition expression.
        cond: Box<Expr>,
        /// True branch expression.
        then_expr: Box<Expr>,
        /// False branch expression.
        else_expr: Box<Expr>,
    },
    /// Function or built-in call (`name(args...)`).
    Call {
        /// Function name.
        name: String,
        /// Argument expressions.
        args: Vec<Expr>,
    },
    /// Type constructor or cast (`color(r, g, b)`, `point "shader" (x, y, z)`, `color texture(...)`).
    Typecast {
        /// Target type.
        ty: SlType,
        /// Optional coordinate space string.
        space: String,
        /// Component or inner expressions.
        args: Vec<Expr>,
    },
    /// Array or vector component indexing (`arr[idx]`).
    ArrayAccess {
        /// Base expression.
        array: Box<Expr>,
        /// Index expression.
        index: Box<Expr>,
    },
    /// Direct component access (`0 = x`, `1 = y`, `2 = z`).
    CompAccess {
        /// Component index (`0`, `1`, or `2`).
        component: u8,
        /// Operand expression.
        operand: Box<Expr>,
    },
}
