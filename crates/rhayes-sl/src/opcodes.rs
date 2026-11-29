//! Shading Language bytecode instruction set, opcodes, and fixed register layout.

/// Maximum nesting depth for user function calls in the VM.
pub const MAX_CALL_DEPTH: usize = 16;

/// Maximum number of shader parameters supported by the `.slo` format.
pub const MAX_PARAMS: usize = 32;

/// Built-in global register: surface position `P` (point, 3 slots: `0..3`).
pub const R_P: u16 = 0;
/// Built-in global register: surface normal `N` (normal, 3 slots: `3..6`).
pub const R_N: u16 = 3;
/// Built-in global register: geometric normal `Ng` (normal, 3 slots: `6..9`).
pub const R_NG: u16 = 6;
/// Built-in global register: incident ray direction `I` (vector, 3 slots: `9..12`).
pub const R_I: u16 = 9;
/// Built-in global register: camera position `E` (point, 3 slots: `12..15`).
pub const R_E: u16 = 12;
/// Built-in global register: surface color `Cs` (color, 3 slots: `15..18`).
pub const R_CS: u16 = 15;
/// Built-in global register: surface opacity `Os` (color, 3 slots: `18..21`).
pub const R_OS: u16 = 18;
/// Built-in global register: output incident color `Ci` (color, 3 slots: `21..24`).
pub const R_CI: u16 = 21;
/// Built-in global register: output incident opacity `Oi` (color, 3 slots: `24..27`).
pub const R_OI: u16 = 24;
/// Built-in global register: texture `s` coordinate (float, slot `27`).
pub const R_S: u16 = 27;
/// Built-in global register: texture `t` coordinate (float, slot `28`).
pub const R_T: u16 = 28;
/// Built-in global register: parametric `u` coordinate (float, slot `29`).
pub const R_U: u16 = 29;
/// Built-in global register: parametric `v` coordinate (float, slot `30`).
pub const R_V: u16 = 30;
/// Built-in global register: parametric derivative `du` (float, slot `31`).
pub const R_DU: u16 = 31;
/// Built-in global register: parametric derivative `dv` (float, slot `32`).
pub const R_DV: u16 = 32;
/// Built-in global register: light direction `L` (vector, 3 slots: `33..36`).
pub const R_L: u16 = 33;
/// Built-in global register: light color `Cl` (color, 3 slots: `36..39`).
pub const R_CL: u16 = 36;
/// Built-in global register: world-space position `Pw` (point, 3 slots: `39..42`).
pub const R_PW: u16 = 39;
/// Built-in global register: illuminated surface point `Ps` (point, 3 slots: `42..45`).
pub const R_PS: u16 = 42;
/// Built-in global register: surface derivative `dPdu` (vector, 3 slots: `45..48`).
pub const R_DPDU: u16 = 45;
/// Built-in global register: surface derivative `dPdv` (vector, 3 slots: `48..51`).
pub const R_DPDV: u16 = 48;
/// First register index available for shader parameters and temporaries (`51`).
pub const R_PARAMS_START: u16 = 51;

/// RSL shader category.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ShaderType {
    /// Surface shader (`surface`).
    Surface = 1,
    /// Light shader (`light`).
    Light = 2,
    /// Displacement shader (`displacement`).
    Displacement = 3,
    /// Volume/atmosphere shader (`volume`).
    Volume = 4,
}

impl ShaderType {
    /// Convert a raw `.slo` byte to a [`ShaderType`].
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            1 => Some(Self::Surface),
            2 => Some(Self::Light),
            3 => Some(Self::Displacement),
            4 => Some(Self::Volume),
            _ => None,
        }
    }

    /// Return the RSL keyword name for this shader type.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Surface => "surface",
            Self::Light => "light",
            Self::Displacement => "displacement",
            Self::Volume => "volume",
        }
    }
}

/// Shader parameter type tags stored in `.slo` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ParamType {
    /// Scalar `float`.
    Float = 1,
    /// RGB `color`.
    Color = 2,
    /// 3D `point`.
    Point = 3,
    /// 3D `vector`.
    Vector = 4,
    /// 3D `normal`.
    Normal = 5,
    /// 4x4 `matrix`.
    Matrix = 6,
    /// `string` literal or path.
    String = 7,
}

impl ParamType {
    /// Convert a raw `.slo` byte to a [`ParamType`].
    pub const fn from_u8(val: u8) -> Option<Self> {
        match val {
            1 => Some(Self::Float),
            2 => Some(Self::Color),
            3 => Some(Self::Point),
            4 => Some(Self::Vector),
            5 => Some(Self::Normal),
            6 => Some(Self::Matrix),
            7 => Some(Self::String),
            _ => None,
        }
    }

    /// Return the RSL keyword name for this parameter type.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Color => "color",
            Self::Point => "point",
            Self::Vector => "vector",
            Self::Normal => "normal",
            Self::Matrix => "matrix",
            Self::String => "string",
        }
    }
}

/// 8-bit VM instruction opcodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Opcode {
    /// `dst = src1 + src2` (float).
    FAdd = 0x01,
    /// `dst = src1 - src2` (float).
    FSub = 0x02,
    /// `dst = src1 * src2` (float).
    FMul = 0x03,
    /// `dst = src1 / src2` (float, returns 0 on divide-by-zero).
    FDiv = 0x04,
    /// `dst = -src1` (float).
    FNeg = 0x05,
    /// `dst = abs(src1)` (float).
    FAbs = 0x06,
    /// `dst = fmod(src1, src2)` (float, returns 0 on mod-by-zero).
    FMod = 0x07,
    /// `dst = pow(src1, src2)` (float).
    FPow = 0x08,
    /// `dst = sqrt(src1)` (float).
    FSqrt = 0x09,
    /// `dst = min(src1, src2)` (float).
    FMin = 0x0A,
    /// `dst = max(src1, src2)` (float).
    FMax = 0x0B,
    /// `dst = floor(src1)` (float).
    FFloor = 0x0C,
    /// `dst = ceil(src1)` (float).
    FCeil = 0x0D,
    /// `dst = sign(src1)` (float).
    FSign = 0x0E,
    /// `dst = round(src1)` (float).
    FRound = 0x0F,

    /// `dst = sin(src1)`.
    FSin = 0x10,
    /// `dst = cos(src1)`.
    FCos = 0x11,
    /// `dst = tan(src1)`.
    FTan = 0x12,
    /// `dst = asin(src1)`.
    FAsin = 0x13,
    /// `dst = acos(src1)`.
    FAcos = 0x14,
    /// `dst = atan(src1)`.
    FAtan = 0x15,
    /// `dst = atan2(src1, src2)`.
    FAtan2 = 0x16,
    /// `dst = exp(src1)`.
    FExp = 0x17,
    /// `dst = log(src1)`.
    FLog = 0x18,

    /// `dst = src1 + src2` (3-component tuple).
    VAdd = 0x20,
    /// `dst = src1 - src2` (3-component tuple).
    VSub = 0x21,
    /// `dst = src1 * src2` (component-wise 3-tuple).
    VMul = 0x22,
    /// `dst = src1 / src2` (component-wise 3-tuple).
    VDiv = 0x23,
    /// `dst = -src1` (3-component tuple).
    VNeg = 0x24,
    /// `dst(tuple) = src1(tuple) * src2(float)`.
    VSMul = 0x25,
    /// `dst(tuple) = src1(tuple) / src2(float)`.
    VSDiv = 0x26,
    /// `dst(float) = dot(src1, src2)`.
    Dot = 0x27,
    /// `dst(tuple) = cross(src1, src2)`.
    Cross = 0x28,
    /// `dst(float) = length(src1)`.
    Length = 0x29,
    /// `dst(tuple) = normalize(src1)`.
    Normalize = 0x2A,
    /// `dst(float) = distance(src1, src2)`.
    Distance = 0x2B,
    /// `dst(tuple) = faceforward(src1, src2)`.
    Faceforward = 0x2C,
    /// `dst(tuple) = reflect(src1, src2)`.
    Reflect = 0x2D,
    /// `dst(float) = src1[flags & 0x3]`.
    VComp = 0x2E,
    /// `dst[flags & 0x3] = src1(float)`.
    VSetComp = 0x2F,

    /// `dst = (src1 == src2) ? 1.0 : 0.0`.
    FEq = 0x30,
    /// `dst = (src1 != src2) ? 1.0 : 0.0`.
    FNe = 0x31,
    /// `dst = (src1 < src2) ? 1.0 : 0.0`.
    FLt = 0x32,
    /// `dst = (src1 <= src2) ? 1.0 : 0.0`.
    FLe = 0x33,
    /// `dst = (src1 > src2) ? 1.0 : 0.0`.
    FGt = 0x34,
    /// `dst = (src1 >= src2) ? 1.0 : 0.0`.
    FGe = 0x35,
    /// `dst = (src1 != 0 && src2 != 0) ? 1.0 : 0.0`.
    And = 0x36,
    /// `dst = (src1 != 0 || src2 != 0) ? 1.0 : 0.0`.
    Or = 0x37,
    /// `dst = (src1 == 0) ? 1.0 : 0.0`.
    Not = 0x38,

    /// `dst = src1` (scalar float copy).
    FMov = 0x40,
    /// `dst = src1` (3-component tuple copy).
    VMov = 0x41,
    /// `dst = const_pool[src1]`.
    FConst = 0x42,
    /// `dst = const_pool[src1..src1 + 3]`.
    VConst = 0x43,
    /// `dst(tuple) = (src1, src1, src1)`.
    FTov = 0x44,

    /// `pc = dst` (unconditional jump).
    Jump = 0x50,
    /// `if regs[src1] != 0.0 { pc = dst }`.
    JumpIf = 0x51,
    /// `if regs[src1] == 0.0 { pc = dst }`.
    JumpIfNot = 0x52,

    /// Begin `illuminance` loop (`dst = end_pc, src1 = P, src2 = N`).
    IlluminanceBegin = 0x60,
    /// End `illuminance` loop (`dst = body_start_pc`).
    IlluminanceEnd = 0x61,
    /// Begin `illuminate` block (`dst = end_pc, src1 = from`).
    IlluminateBegin = 0x62,
    /// End `illuminate` block.
    IlluminateEnd = 0x63,
    /// Begin `solar` block (`dst = end_pc, src1 = axis`).
    SolarBegin = 0x64,
    /// End `solar` block.
    SolarEnd = 0x65,
    /// `dst = ambient()`.
    Ambient = 0x66,
    /// `dst = diffuse(src1=Nf)`.
    Diffuse = 0x67,
    /// `dst = specular(src1=Nf, src2=roughness)`.
    Specular = 0x68,

    /// `dst = texture(string_table[src2], coords=src1)`.
    Texture = 0x70,
    /// `dst = shadow(string_table[src2], P=src1)`.
    Shadow = 0x71,
    /// `dst = environment(string_table[src2], dir=src1)`.
    EnvMap = 0x72,
    /// `dst = noise(src1)` (1D).
    Noise1 = 0x73,
    /// `dst = noise(src1, src2)` (2D).
    Noise2 = 0x74,
    /// `dst = noise(src1)` (3D point).
    Noise3 = 0x75,
    /// `dst = pnoise(src1, src2)`.
    PNoise = 0x76,
    /// `dst = cellnoise(src1)`.
    CellNoise = 0x77,

    /// `dst = transform(space=string_table[src2], src1)`.
    Transform = 0x90,
    /// `dst = ntransform(space=string_table[src2], src1)`.
    NTransform = 0x91,
    /// `dst = vtransform(space=string_table[src2], src1)`.
    VTransform = 0x92,
    /// `dst = Du(src1)`.
    Du = 0x93,
    /// `dst = Dv(src1)`.
    Dv = 0x94,
    /// `dst = area(src1)`.
    Area = 0x95,
    /// `dst = calculatenormal(src1)`.
    CalcNormal = 0x96,
    /// `printf(string_table[src1], args_base=dst, count=src2)`.
    Printf = 0x97,
    /// Inverse `transform` (from named space `src2` to current).
    TransformInv = 0x98,
    /// Inverse `ntransform` (from named space `src2` to current).
    NTransformInv = 0x99,
    /// Inverse `vtransform` (from named space `src2` to current).
    VTransformInv = 0x9A,

    /// Push `pc`; `pc = dst`.
    Call = 0xA0,
    /// Pop `pc` (return from user function).
    Ret = 0xA1,

    /// Terminate shader execution.
    Halt = 0xFF,
}

impl Opcode {
    /// Decode an 8-bit raw opcode byte into [`Opcode`].
    pub const fn from_u8(byte: u8) -> Option<Self> {
        match byte {
            0x01 => Some(Self::FAdd),
            0x02 => Some(Self::FSub),
            0x03 => Some(Self::FMul),
            0x04 => Some(Self::FDiv),
            0x05 => Some(Self::FNeg),
            0x06 => Some(Self::FAbs),
            0x07 => Some(Self::FMod),
            0x08 => Some(Self::FPow),
            0x09 => Some(Self::FSqrt),
            0x0A => Some(Self::FMin),
            0x0B => Some(Self::FMax),
            0x0C => Some(Self::FFloor),
            0x0D => Some(Self::FCeil),
            0x0E => Some(Self::FSign),
            0x0F => Some(Self::FRound),
            0x10 => Some(Self::FSin),
            0x11 => Some(Self::FCos),
            0x12 => Some(Self::FTan),
            0x13 => Some(Self::FAsin),
            0x14 => Some(Self::FAcos),
            0x15 => Some(Self::FAtan),
            0x16 => Some(Self::FAtan2),
            0x17 => Some(Self::FExp),
            0x18 => Some(Self::FLog),
            0x20 => Some(Self::VAdd),
            0x21 => Some(Self::VSub),
            0x22 => Some(Self::VMul),
            0x23 => Some(Self::VDiv),
            0x24 => Some(Self::VNeg),
            0x25 => Some(Self::VSMul),
            0x26 => Some(Self::VSDiv),
            0x27 => Some(Self::Dot),
            0x28 => Some(Self::Cross),
            0x29 => Some(Self::Length),
            0x2A => Some(Self::Normalize),
            0x2B => Some(Self::Distance),
            0x2C => Some(Self::Faceforward),
            0x2D => Some(Self::Reflect),
            0x2E => Some(Self::VComp),
            0x2F => Some(Self::VSetComp),
            0x30 => Some(Self::FEq),
            0x31 => Some(Self::FNe),
            0x32 => Some(Self::FLt),
            0x33 => Some(Self::FLe),
            0x34 => Some(Self::FGt),
            0x35 => Some(Self::FGe),
            0x36 => Some(Self::And),
            0x37 => Some(Self::Or),
            0x38 => Some(Self::Not),
            0x40 => Some(Self::FMov),
            0x41 => Some(Self::VMov),
            0x42 => Some(Self::FConst),
            0x43 => Some(Self::VConst),
            0x44 => Some(Self::FTov),
            0x50 => Some(Self::Jump),
            0x51 => Some(Self::JumpIf),
            0x52 => Some(Self::JumpIfNot),
            0x60 => Some(Self::IlluminanceBegin),
            0x61 => Some(Self::IlluminanceEnd),
            0x62 => Some(Self::IlluminateBegin),
            0x63 => Some(Self::IlluminateEnd),
            0x64 => Some(Self::SolarBegin),
            0x65 => Some(Self::SolarEnd),
            0x66 => Some(Self::Ambient),
            0x67 => Some(Self::Diffuse),
            0x68 => Some(Self::Specular),
            0x70 => Some(Self::Texture),
            0x71 => Some(Self::Shadow),
            0x72 => Some(Self::EnvMap),
            0x73 => Some(Self::Noise1),
            0x74 => Some(Self::Noise2),
            0x75 => Some(Self::Noise3),
            0x76 => Some(Self::PNoise),
            0x77 => Some(Self::CellNoise),
            0x90 => Some(Self::Transform),
            0x91 => Some(Self::NTransform),
            0x92 => Some(Self::VTransform),
            0x93 => Some(Self::Du),
            0x94 => Some(Self::Dv),
            0x95 => Some(Self::Area),
            0x96 => Some(Self::CalcNormal),
            0x97 => Some(Self::Printf),
            0x98 => Some(Self::TransformInv),
            0x99 => Some(Self::NTransformInv),
            0x9A => Some(Self::VTransformInv),
            0xA0 => Some(Self::Call),
            0xA1 => Some(Self::Ret),
            0xFF => Some(Self::Halt),
            _ => None,
        }
    }
}

/// Encode an instruction word with explicit flags.
#[inline]
pub const fn encode(op: Opcode, flags: u8, dst: u16, src1: u16, src2: u16) -> u64 {
    ((op as u64) << 56)
        | ((flags as u64) << 48)
        | ((dst as u64) << 32)
        | ((src1 as u64) << 16)
        | (src2 as u64)
}

/// Encode an instruction word with `flags = 0`.
#[inline]
pub const fn instr(op: Opcode, dst: u16, src1: u16, src2: u16) -> u64 {
    encode(op, 0, dst, src1, src2)
}

/// Encode an instruction word with explicit flags (alias for [`encode`]).
#[inline]
pub const fn instr_f(op: Opcode, flags: u8, dst: u16, src1: u16, src2: u16) -> u64 {
    encode(op, flags, dst, src1, src2)
}

/// Extract the 8-bit opcode byte from a 64-bit instruction word.
#[inline]
pub const fn decode_op(word: u64) -> u8 {
    ((word >> 56) & 0xFF) as u8
}

/// Extract the 8-bit flags byte from a 64-bit instruction word.
#[inline]
pub const fn decode_flags(word: u64) -> u8 {
    ((word >> 48) & 0xFF) as u8
}

/// Extract the 16-bit `dst` field from a 64-bit instruction word.
#[inline]
pub const fn decode_dst(word: u64) -> u16 {
    ((word >> 32) & 0xFFFF) as u16
}

/// Extract the 16-bit `src1` field from a 64-bit instruction word.
#[inline]
pub const fn decode_src1(word: u64) -> u16 {
    ((word >> 16) & 0xFFFF) as u16
}

/// Extract the 16-bit `src2` field from a 64-bit instruction word.
#[inline]
pub const fn decode_src2(word: u64) -> u16 {
    (word & 0xFFFF) as u16
}
