//! Pixel reconstruction filter functions.

/// Box pixel filter (`RiBoxFilter`), returning `1.0` everywhere in the filter window.
#[inline]
pub fn box_filter(_x: f32, _y: f32, _xwidth: f32, _ywidth: f32) -> f32 {
    1.0
}

/// Separable triangle (tent) pixel filter (`RiTriangleFilter`).
#[inline]
pub fn triangle_filter(x: f32, y: f32, xwidth: f32, ywidth: f32) -> f32 {
    let fx = 1.0 - x.abs() / (xwidth * 0.5);
    let fy = 1.0 - y.abs() / (ywidth * 0.5);
    fx.max(0.0) * fy.max(0.0)
}

/// Separable Gaussian pixel filter (`RiGaussianFilter`).
#[inline]
pub fn gaussian_filter(x: f32, y: f32, xwidth: f32, ywidth: f32) -> f32 {
    let sigma_x = xwidth * 0.25;
    let sigma_y = ywidth * 0.25;
    let gx = (-(x * x) / (2.0 * sigma_x * sigma_x)).exp();
    let gy = (-(y * y) / (2.0 * sigma_y * sigma_y)).exp();
    gx * gy
}

/// Pixel reconstruction filter configured via `PixelFilter`.
#[derive(Debug, Clone, Copy, Default)]
pub enum PixelFilter {
    /// Uniform box filter (`"box"`).
    #[default]
    Box,
    /// Linear tent filter (`"triangle"`).
    Triangle,
    /// Gaussian filter (`"gaussian"`).
    Gaussian,
    /// User-provided filter callback `(x, y, xwidth, ywidth) -> weight`.
    Custom(fn(f32, f32, f32, f32) -> f32),
}

impl PixelFilter {
    /// Resolve a filter name (`"box"`, `"triangle"`, `"gaussian"`) to a [`PixelFilter`].
    ///
    /// Unrecognized names fall back to [`PixelFilter::Box`], matching C `render.c`.
    pub fn from_name(name: &str) -> Self {
        match name {
            "triangle" => Self::Triangle,
            "gaussian" => Self::Gaussian,
            _ => Self::Box,
        }
    }

    /// Evaluate the filter weight at offset `(x, y)` for filter widths `(xwidth, ywidth)`.
    #[inline]
    pub fn eval(self, x: f32, y: f32, xwidth: f32, ywidth: f32) -> f32 {
        match self {
            Self::Box => box_filter(x, y, xwidth, ywidth),
            Self::Triangle => triangle_filter(x, y, xwidth, ywidth),
            Self::Gaussian => gaussian_filter(x, y, xwidth, ywidth),
            Self::Custom(func) => func(x, y, xwidth, ywidth),
        }
    }
}

impl From<&str> for PixelFilter {
    fn from(name: &str) -> Self {
        Self::from_name(name)
    }
}

impl From<fn(f32, f32, f32, f32) -> f32> for PixelFilter {
    fn from(func: fn(f32, f32, f32, f32) -> f32) -> Self {
        Self::Custom(func)
    }
}
