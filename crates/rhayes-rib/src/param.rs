//! RIB parameter tokens, values, and lookup helpers.

use std::ops::Deref;

use rhayes_core::{Color, Mat4, Vec3};

/// Typed payload of a RenderMan parameter list entry.
#[derive(Debug, Clone, PartialEq)]
pub enum ParamValue {
    /// Floating-point scalar or array (`float`, `color`, `point`, `vector`, `normal`, `hpoint`, `matrix`).
    Floats(Vec<f32>),
    /// Integer scalar or array (`integer`).
    Ints(Vec<i32>),
    /// String scalar or array (`string`).
    Strings(Vec<String>),
}

impl ParamValue {
    /// Return the underlying float slice if this value is [`ParamValue::Floats`].
    #[inline]
    pub fn as_floats(&self) -> Option<&[f32]> {
        match self {
            Self::Floats(v) => Some(v),
            _ => None,
        }
    }

    /// Return the underlying integer slice if this value is [`ParamValue::Ints`].
    #[inline]
    pub fn as_ints(&self) -> Option<&[i32]> {
        match self {
            Self::Ints(v) => Some(v),
            _ => None,
        }
    }

    /// Return the underlying string slice if this value is [`ParamValue::Strings`].
    #[inline]
    pub fn as_strings(&self) -> Option<&[String]> {
        match self {
            Self::Strings(v) => Some(v),
            _ => None,
        }
    }

    /// Return the first scalar as `f32`, converting from `Ints` if necessary.
    #[inline]
    pub fn as_float(&self) -> Option<f32> {
        match self {
            Self::Floats(v) => v.first().copied(),
            Self::Ints(v) => v.first().map(|&i| i as f32),
            Self::Strings(_) => None,
        }
    }

    /// Return the first scalar as `i32`, converting from `Floats` if necessary.
    #[inline]
    pub fn as_int(&self) -> Option<i32> {
        match self {
            Self::Ints(v) => v.first().copied(),
            Self::Floats(v) => v.first().map(|&f| f as i32),
            Self::Strings(_) => None,
        }
    }

    /// Return the first string element if this value is [`ParamValue::Strings`].
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Strings(v) => v.first().map(String::as_str),
            _ => None,
        }
    }

    /// Interpret the first 3 floats as an RGB [`Color`].
    #[inline]
    pub fn as_color(&self) -> Option<Color> {
        let f = self.as_floats()?;
        if f.len() >= 3 {
            Some(Color::new(f[0], f[1], f[2]))
        } else {
            None
        }
    }

    /// Interpret the first 3 floats as a 3D point/vector/normal [`Vec3`].
    #[inline]
    pub fn as_vec3(&self) -> Option<Vec3> {
        let f = self.as_floats()?;
        if f.len() >= 3 {
            Some(Vec3::new(f[0], f[1], f[2]))
        } else {
            None
        }
    }

    /// Interpret the first 16 floats as a row-major [`Mat4`].
    #[inline]
    pub fn as_mat4(&self) -> Option<Mat4> {
        let f = self.as_floats()?;
        if f.len() >= 16 {
            Some(Mat4::from_rows([
                [f[0], f[1], f[2], f[3]],
                [f[4], f[5], f[6], f[7]],
                [f[8], f[9], f[10], f[11]],
                [f[12], f[13], f[14], f[15]],
            ]))
        } else {
            None
        }
    }

    /// Number of scalar elements stored in this value.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Floats(v) => v.len(),
            Self::Ints(v) => v.len(),
            Self::Strings(v) => v.len(),
        }
    }

    /// Return `true` if this value contains zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl From<f32> for ParamValue {
    fn from(v: f32) -> Self {
        Self::Floats(vec![v])
    }
}

impl From<Vec<f32>> for ParamValue {
    fn from(v: Vec<f32>) -> Self {
        Self::Floats(v)
    }
}

impl From<&[f32]> for ParamValue {
    fn from(v: &[f32]) -> Self {
        Self::Floats(v.to_vec())
    }
}

impl From<i32> for ParamValue {
    fn from(v: i32) -> Self {
        Self::Ints(vec![v])
    }
}

impl From<Vec<i32>> for ParamValue {
    fn from(v: Vec<i32>) -> Self {
        Self::Ints(v)
    }
}

impl From<&[i32]> for ParamValue {
    fn from(v: &[i32]) -> Self {
        Self::Ints(v.to_vec())
    }
}

impl From<String> for ParamValue {
    fn from(v: String) -> Self {
        Self::Strings(vec![v])
    }
}

impl From<&str> for ParamValue {
    fn from(v: &str) -> Self {
        Self::Strings(vec![v.to_owned()])
    }
}

impl From<Vec<String>> for ParamValue {
    fn from(v: Vec<String>) -> Self {
        Self::Strings(v)
    }
}

impl From<Color> for ParamValue {
    fn from(c: Color) -> Self {
        Self::Floats(vec![c.r, c.g, c.b])
    }
}

impl From<Vec3> for ParamValue {
    fn from(v: Vec3) -> Self {
        Self::Floats(vec![v.x, v.y, v.z])
    }
}

impl From<Mat4> for ParamValue {
    fn from(m: Mat4) -> Self {
        let mut flat = Vec::with_capacity(16);
        for row in m.m {
            flat.extend_from_slice(&row);
        }
        Self::Floats(flat)
    }
}

/// Single token-value pair in a RenderMan parameter list.
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    /// Bare parameter token name (e.g., `"P"`, `"fov"`, `"intensity"`).
    pub token: String,
    /// Parameter value payload.
    pub value: ParamValue,
}

impl Param {
    /// Construct a parameter from a token name and value.
    pub fn new(token: impl Into<String>, value: impl Into<ParamValue>) -> Self {
        Self {
            token: token.into(),
            value: value.into(),
        }
    }

    /// Construct a single-float parameter.
    pub fn float(token: impl Into<String>, value: f32) -> Self {
        Self::new(token, ParamValue::Floats(vec![value]))
    }

    /// Construct a float-array parameter.
    pub fn floats(token: impl Into<String>, values: impl Into<Vec<f32>>) -> Self {
        Self::new(token, ParamValue::Floats(values.into()))
    }

    /// Construct a single-integer parameter.
    pub fn int(token: impl Into<String>, value: i32) -> Self {
        Self::new(token, ParamValue::Ints(vec![value]))
    }

    /// Construct an integer-array parameter.
    pub fn ints(token: impl Into<String>, values: impl Into<Vec<i32>>) -> Self {
        Self::new(token, ParamValue::Ints(values.into()))
    }

    /// Construct a single-string parameter.
    pub fn string(token: impl Into<String>, value: impl Into<String>) -> Self {
        Self::new(token, ParamValue::Strings(vec![value.into()]))
    }

    /// Construct a string-array parameter.
    pub fn strings(token: impl Into<String>, values: impl Into<Vec<String>>) -> Self {
        Self::new(token, ParamValue::Strings(values.into()))
    }

    /// Construct an RGB [`Color`] parameter.
    pub fn color(token: impl Into<String>, color: Color) -> Self {
        Self::new(token, ParamValue::from(color))
    }

    /// Construct a 3D point/vector [`Vec3`] parameter.
    pub fn point(token: impl Into<String>, point: Vec3) -> Self {
        Self::new(token, ParamValue::from(point))
    }

    /// Construct a 4x4 [`Mat4`] parameter.
    pub fn mat4(token: impl Into<String>, matrix: Mat4) -> Self {
        Self::new(token, ParamValue::from(matrix))
    }
}

/// Lookup helpers for parameter slices (`&[Param]`).
pub trait ParamListExt {
    /// Find the first parameter matching `token`.
    fn find(&self, token: &str) -> Option<&Param>;

    /// Find the last parameter matching `token` (in case a parameter is overridden).
    fn find_last(&self, token: &str) -> Option<&Param>;

    /// Look up a scalar `f32` parameter by token name.
    fn float(&self, token: &str) -> Option<f32>;

    /// Look up a float-slice parameter by token name.
    fn floats(&self, token: &str) -> Option<&[f32]>;

    /// Look up a scalar `i32` parameter by token name.
    fn int(&self, token: &str) -> Option<i32>;

    /// Look up an integer-slice parameter by token name.
    fn ints(&self, token: &str) -> Option<&[i32]>;

    /// Look up a scalar string parameter by token name.
    fn string(&self, token: &str) -> Option<&str>;

    /// Look up a string-slice parameter by token name.
    fn strings(&self, token: &str) -> Option<&[String]>;

    /// Look up an RGB [`Color`] parameter by token name.
    fn color(&self, token: &str) -> Option<Color>;

    /// Look up a 3D point/vector [`Vec3`] parameter by token name.
    fn point(&self, token: &str) -> Option<Vec3>;

    /// Look up a 4x4 [`Mat4`] parameter by token name.
    fn mat4(&self, token: &str) -> Option<Mat4>;
}

impl ParamListExt for [Param] {
    #[inline]
    fn find(&self, token: &str) -> Option<&Param> {
        self.iter().find(|p| p.token == token)
    }

    #[inline]
    fn find_last(&self, token: &str) -> Option<&Param> {
        self.iter().rfind(|p| p.token == token)
    }

    #[inline]
    fn float(&self, token: &str) -> Option<f32> {
        self.find(token).and_then(|p| p.value.as_float())
    }

    #[inline]
    fn floats(&self, token: &str) -> Option<&[f32]> {
        self.find(token).and_then(|p| p.value.as_floats())
    }

    #[inline]
    fn int(&self, token: &str) -> Option<i32> {
        self.find(token).and_then(|p| p.value.as_int())
    }

    #[inline]
    fn ints(&self, token: &str) -> Option<&[i32]> {
        self.find(token).and_then(|p| p.value.as_ints())
    }

    #[inline]
    fn string(&self, token: &str) -> Option<&str> {
        self.find(token).and_then(|p| p.value.as_str())
    }

    #[inline]
    fn strings(&self, token: &str) -> Option<&[String]> {
        self.find(token).and_then(|p| p.value.as_strings())
    }

    #[inline]
    fn color(&self, token: &str) -> Option<Color> {
        self.find(token).and_then(|p| p.value.as_color())
    }

    #[inline]
    fn point(&self, token: &str) -> Option<Vec3> {
        self.find(token).and_then(|p| p.value.as_vec3())
    }

    #[inline]
    fn mat4(&self, token: &str) -> Option<Mat4> {
        self.find(token).and_then(|p| p.value.as_mat4())
    }
}

/// Owned list of RenderMan [`Param`] entries with convenient builder and lookup methods.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParamList(Vec<Param>);

impl ParamList {
    /// Create an empty parameter list.
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// Create a parameter list from an existing vector.
    pub fn from_vec(params: Vec<Param>) -> Self {
        Self(params)
    }

    /// Append a parameter to the list.
    pub fn push(&mut self, param: Param) {
        self.0.push(param);
    }

    /// Append a parameter in builder style.
    pub fn with(mut self, param: Param) -> Self {
        self.0.push(param);
        self
    }

    /// Borrow the underlying parameter slice.
    pub fn as_slice(&self) -> &[Param] {
        &self.0
    }

    /// Consume the list and return the inner vector.
    pub fn into_vec(self) -> Vec<Param> {
        self.0
    }
}

impl Deref for ParamList {
    type Target = [Param];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<[Param]> for ParamList {
    fn as_ref(&self) -> &[Param] {
        &self.0
    }
}

impl From<Vec<Param>> for ParamList {
    fn from(v: Vec<Param>) -> Self {
        Self(v)
    }
}

impl FromIterator<Param> for ParamList {
    fn from_iter<T: IntoIterator<Item = Param>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

impl IntoIterator for ParamList {
    type Item = Param;
    type IntoIter = std::vec::IntoIter<Param>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a> IntoIterator for &'a ParamList {
    type Item = &'a Param;
    type IntoIter = std::slice::Iter<'a, Param>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}
