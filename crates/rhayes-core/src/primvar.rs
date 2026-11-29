//! Primitive variable (primvar) types and storage classes.

/// Interpolation storage class for primitive variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StorageClass {
    /// One value per primitive.
    Constant,
    /// One value per face or patch.
    #[default]
    Uniform,
    /// One value per parametric corner (bilinear interpolation).
    Varying,
    /// One value per control vertex (basis interpolation).
    Vertex,
}

/// Data type for primitive variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VarType {
    /// 1 float component.
    #[default]
    Float,
    /// 1 integer component.
    Integer,
    /// 1 string component.
    String,
    /// 3 float components (RGB).
    Color,
    /// 3 float components (XYZ point).
    Point,
    /// 3 float components (XYZ vector).
    Vector,
    /// 3 float components (XYZ normal).
    Normal,
    /// 4 float components (homogeneous point).
    Hpoint,
    /// 16 float components (4x4 matrix).
    Matrix,
}

impl VarType {
    /// Number of scalar components per element.
    #[inline]
    pub const fn component_count(self) -> usize {
        match self {
            Self::Float | Self::Integer | Self::String => 1,
            Self::Color | Self::Point | Self::Vector | Self::Normal => 3,
            Self::Hpoint => 4,
            Self::Matrix => 16,
        }
    }
}

/// Typed payload for a primitive variable.
#[derive(Debug, Clone, PartialEq)]
pub enum PrimVarData {
    /// Float-backed types (`Float`, `Color`, `Point`, `Vector`, `Normal`, `Hpoint`, `Matrix`).
    Floats(Vec<f32>),
    /// Integer-backed type (`Integer`).
    Ints(Vec<i32>),
    /// String-backed type (`String`).
    Strings(Vec<String>),
}

/// User-declared variable attached to a primitive or micropolygon grid.
#[derive(Debug, Clone, PartialEq)]
pub struct PrimVar {
    /// Variable name (e.g., `"Cs"`, `"temperature"`).
    pub name: String,
    /// Storage class.
    pub sclass: StorageClass,
    /// Element type.
    pub var_type: VarType,
    /// Number of logical elements (1 for uniform, vertex count for varying).
    pub count: usize,
    /// Typed element data.
    pub data: PrimVarData,
}

impl PrimVar {
    /// Return float slice if this primvar holds float data.
    #[inline]
    pub fn as_floats(&self) -> Option<&[f32]> {
        match &self.data {
            PrimVarData::Floats(v) => Some(v),
            _ => None,
        }
    }

    /// Return integer slice if this primvar holds integer data.
    #[inline]
    pub fn as_ints(&self) -> Option<&[i32]> {
        match &self.data {
            PrimVarData::Ints(v) => Some(v),
            _ => None,
        }
    }

    /// Return string slice if this primvar holds string data.
    #[inline]
    pub fn as_strings(&self) -> Option<&[String]> {
        match &self.data {
            PrimVarData::Strings(v) => Some(v),
            _ => None,
        }
    }
}
