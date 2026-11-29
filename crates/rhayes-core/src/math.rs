//! Vector, matrix, bounding box, and scalar math utilities.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// Epsilon matching `RH_EPSILON` in the original C implementation.
pub const EPSILON: f32 = 1.0e-5;

/// Pi constant in `f32`.
pub const PI: f32 = std::f32::consts::PI;

/// 2D vector.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec2 {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
}

impl Vec2 {
    /// Create a new 2D vector.
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

/// 3D vector or point.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
    /// Z coordinate.
    pub z: f32,
}

impl Vec3 {
    /// Zero vector `(0, 0, 0)`.
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    /// Create a new 3D vector.
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Dot product of two vectors.
    #[inline]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Cross product of two vectors.
    #[inline]
    pub fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }

    /// Squared Euclidean length.
    #[inline]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    /// Euclidean length.
    #[inline]
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    /// Normalize vector, returning `self` unchanged if length <= [`EPSILON`].
    #[inline]
    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > EPSILON { self / len } else { self }
    }

    /// Linearly interpolate between `self` and `other`.
    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        self * (1.0 - t) + other * t
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Mul<Vec3> for f32 {
    type Output = Vec3;
    #[inline]
    fn mul(self, rhs: Vec3) -> Vec3 {
        rhs * self
    }
}

impl Div<f32> for Vec3 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f32) -> Self {
        if rhs == 0.0 {
            return self;
        }
        let inv = 1.0 / rhs;
        Self::new(self.x * inv, self.y * inv, self.z * inv)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// 4D homogeneous vector.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec4 {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
    /// Z coordinate.
    pub z: f32,
    /// W coordinate.
    pub w: f32,
}

impl Vec4 {
    /// Create a new 4D vector.
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }
}

/// 4x4 row-major transformation matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat4 {
    /// Row-major elements `m[row][col]`.
    pub m: [[f32; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::identity()
    }
}

impl Mat4 {
    /// Zero matrix.
    pub const ZERO: Self = Self { m: [[0.0; 4]; 4] };

    /// Identity matrix.
    #[inline]
    pub const fn identity() -> Self {
        Self {
            m: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Construct from row-major 4x4 array.
    #[inline]
    pub const fn from_rows(m: [[f32; 4]; 4]) -> Self {
        Self { m }
    }

    /// Translation matrix.
    #[inline]
    pub const fn translate(x: f32, y: f32, z: f32) -> Self {
        Self {
            m: [
                [1.0, 0.0, 0.0, x],
                [0.0, 1.0, 0.0, y],
                [0.0, 0.0, 1.0, z],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Scale matrix.
    #[inline]
    pub const fn scale(x: f32, y: f32, z: f32) -> Self {
        Self {
            m: [
                [x, 0.0, 0.0, 0.0],
                [0.0, y, 0.0, 0.0],
                [0.0, 0.0, z, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Matrix multiplication `self * rhs`.
    #[inline]
    pub fn mul_mat(self, rhs: Self) -> Self {
        let mut r = [[0.0; 4]; 4];
        for (i, row) in r.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += self.m[i][k] * rhs.m[k][j];
                }
                *cell = sum;
            }
        }
        Self { m: r }
    }

    /// Multiply matrix by 4D column vector.
    #[inline]
    pub fn mul_vec4(self, v: Vec4) -> Vec4 {
        Vec4 {
            x: self.m[0][0] * v.x + self.m[0][1] * v.y + self.m[0][2] * v.z + self.m[0][3] * v.w,
            y: self.m[1][0] * v.x + self.m[1][1] * v.y + self.m[1][2] * v.z + self.m[1][3] * v.w,
            z: self.m[2][0] * v.x + self.m[2][1] * v.y + self.m[2][2] * v.z + self.m[2][3] * v.w,
            w: self.m[3][0] * v.x + self.m[3][1] * v.y + self.m[3][2] * v.z + self.m[3][3] * v.w,
        }
    }

    /// Transform a 3D point (assumes `w = 1`, performs perspective divide if `w != 1`).
    #[inline]
    pub fn mul_point(self, p: Vec3) -> Vec3 {
        let r = self.mul_vec4(Vec4::new(p.x, p.y, p.z, 1.0));
        if r.w.abs() > EPSILON && (r.w - 1.0).abs() > EPSILON {
            let inv_w = 1.0 / r.w;
            Vec3::new(r.x * inv_w, r.y * inv_w, r.z * inv_w)
        } else {
            Vec3::new(r.x, r.y, r.z)
        }
    }

    /// Transform a 3D direction vector (assumes `w = 0`).
    #[inline]
    pub fn mul_dir(self, d: Vec3) -> Vec3 {
        let r = self.mul_vec4(Vec4::new(d.x, d.y, d.z, 0.0));
        Vec3::new(r.x, r.y, r.z)
    }

    /// Transpose of this matrix.
    #[inline]
    pub fn transpose(self) -> Self {
        let mut r = [[0.0; 4]; 4];
        for (i, row) in r.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = self.m[j][i];
            }
        }
        Self { m: r }
    }

    /// Invert using Gauss-Jordan elimination with partial pivoting.
    /// Returns [`Mat4::identity()`] if singular, matching `rh_mat4_inverse`.
    pub fn inverse(self) -> Self {
        let mut temp = [[0.0_f32; 8]; 4];
        for i in 0..4 {
            for j in 0..4 {
                temp[i][j] = self.m[i][j];
                temp[i][j + 4] = if i == j { 1.0 } else { 0.0 };
            }
        }

        for i in 0..4 {
            let mut pivot = i;
            let mut max_val = temp[i][i].abs();
            for (k, row) in temp.iter().enumerate().skip(i + 1) {
                if row[i].abs() > max_val {
                    max_val = row[i].abs();
                    pivot = k;
                }
            }

            if pivot != i {
                temp.swap(i, pivot);
            }

            if temp[i][i].abs() < EPSILON {
                return Self::identity();
            }

            let div = temp[i][i];
            for val in &mut temp[i] {
                *val /= div;
            }

            let pivot_row = temp[i];
            for (k, row) in temp.iter_mut().enumerate() {
                if k != i {
                    let mul = row[i];
                    for (cell, &p) in row.iter_mut().zip(&pivot_row) {
                        *cell -= mul * p;
                    }
                }
            }
        }

        let mut r = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                r[i][j] = temp[i][j + 4];
            }
        }
        Self { m: r }
    }
}

impl Mul for Mat4 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_mat(rhs)
    }
}

/// 3D axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Bounds3 {
    /// Minimum corner.
    pub min: Vec3,
    /// Maximum corner.
    pub max: Vec3,
}

impl Bounds3 {
    /// Create a bounding box from min and max corners.
    #[inline]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }
}

/// Clamp `v` to `[min, max]`.
#[inline]
pub fn clamp(v: f32, min: f32, max: f32) -> f32 {
    v.clamp(min, max)
}

/// Linearly interpolate between `a` and `b`.
#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + t * (b - a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec3_ops_and_normalize() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(4.0, 5.0, 6.0);
        assert_eq!(a + b, Vec3::new(5.0, 7.0, 9.0));
        assert_eq!(b - a, Vec3::new(3.0, 3.0, 3.0));
        assert!((a.dot(b) - 32.0).abs() < 1e-6);
        assert_eq!(
            Vec3::new(1.0, 0.0, 0.0).cross(Vec3::new(0.0, 1.0, 0.0)),
            Vec3::new(0.0, 0.0, 1.0)
        );
        let n = Vec3::new(3.0, 4.0, 0.0).normalize();
        assert!((n.length() - 1.0).abs() < 1e-6);
        assert_eq!(Vec3::ZERO.normalize(), Vec3::ZERO);
    }

    #[test]
    fn mat4_inverse_roundtrip() {
        let m = Mat4::translate(3.0, -4.0, 5.0) * Mat4::scale(2.0, 0.5, 4.0);
        let inv = m.inverse();
        let id = m * inv;
        for i in 0..4 {
            for j in 0..4 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (id.m[i][j] - want).abs() < 1e-5,
                    "id[{i}][{j}] = {}",
                    id.m[i][j]
                );
            }
        }
        assert_eq!(Mat4::ZERO.inverse(), Mat4::identity());
    }
}
