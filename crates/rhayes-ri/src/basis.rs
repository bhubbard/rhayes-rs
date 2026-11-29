//! Standard RenderMan spline basis matrices for bicubic patches.

use rhayes_core::Mat4;

/// Cubic Bezier basis matrix (`RiBezierBasis`).
pub const BEZIER_BASIS: Mat4 = Mat4::from_rows([
    [-1.0, 3.0, -3.0, 1.0],
    [3.0, -6.0, 3.0, 0.0],
    [-3.0, 3.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
]);

/// Uniform cubic B-spline basis matrix (`RiBSplineBasis`).
pub const BSPLINE_BASIS: Mat4 = Mat4::from_rows([
    [-1.0 / 6.0, 3.0 / 6.0, -3.0 / 6.0, 1.0 / 6.0],
    [3.0 / 6.0, -6.0 / 6.0, 3.0 / 6.0, 0.0],
    [-3.0 / 6.0, 0.0, 3.0 / 6.0, 0.0],
    [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0, 0.0],
]);

/// Catmull-Rom spline basis matrix (`RiCatmullRomBasis`).
pub const CATMULL_ROM_BASIS: Mat4 = Mat4::from_rows([
    [-0.5, 1.5, -1.5, 0.5],
    [1.0, -2.5, 2.0, -0.5],
    [-0.5, 0.0, 0.5, 0.0],
    [0.0, 1.0, 0.0, 0.0],
]);

/// Hermite spline basis matrix (`RiHermiteBasis`).
pub const HERMITE_BASIS: Mat4 = Mat4::from_rows([
    [2.0, -2.0, 1.0, 1.0],
    [-3.0, 3.0, -2.0, -1.0],
    [0.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
]);

/// Power basis matrix (`RiPowerBasis`).
pub const POWER_BASIS: Mat4 = Mat4::identity();

/// Spline basis matrix specification accepted by [`crate::RiContext::basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Basis {
    /// Cubic Bezier basis (`"bezier"`).
    Bezier,
    /// Uniform cubic B-spline basis (`"bspline"` / `"b-spline"`).
    BSpline,
    /// Catmull-Rom spline basis (`"catmull-rom"`).
    CatmullRom,
    /// Hermite spline basis (`"hermite"`).
    Hermite,
    /// Power basis (`"power"`).
    Power,
    /// Explicit 4x4 basis matrix.
    Custom(Mat4),
}

impl Basis {
    /// Convert this basis specification into its 4x4 [`Mat4`] matrix.
    pub const fn to_matrix(self) -> Mat4 {
        match self {
            Self::Bezier => BEZIER_BASIS,
            Self::BSpline => BSPLINE_BASIS,
            Self::CatmullRom => CATMULL_ROM_BASIS,
            Self::Hermite => HERMITE_BASIS,
            Self::Power => POWER_BASIS,
            Self::Custom(m) => m,
        }
    }
}

impl From<Mat4> for Basis {
    fn from(m: Mat4) -> Self {
        Self::Custom(m)
    }
}

impl From<&str> for Basis {
    fn from(name: &str) -> Self {
        match name {
            "bspline" | "b-spline" => Self::BSpline,
            "catmull-rom" => Self::CatmullRom,
            "hermite" => Self::Hermite,
            "power" => Self::Power,
            _ => Self::Bezier,
        }
    }
}

/// Resolve a standard RenderMan basis name to its [`Mat4`] matrix.
///
/// Defaults to [`BEZIER_BASIS`] for `"bezier"` or unrecognized names.
pub fn basis_from_name(name: &str) -> Mat4 {
    Basis::from(name).to_matrix()
}
