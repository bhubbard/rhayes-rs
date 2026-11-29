//! Parametric REYES primitives, micropolygon grids, splitting, and dicing.

use crate::color::Color;
use crate::math::{Bounds3, Mat4, PI, Vec3, lerp};
use crate::primvar::PrimVar;

/// Micropolygon grid produced by dicing a primitive.
#[derive(Debug, Clone)]
pub struct MicroGrid {
    /// Grid width (`u` dimension, in vertices).
    pub width: usize,
    /// Grid height (`v` dimension, in vertices).
    pub height: usize,
    /// Vertex positions (object, camera, or screen space depending on stage).
    pub positions: Vec<Vec3>,
    /// Shaded premultiplied colors (`Ci`).
    pub colors: Vec<Color>,
    /// Shaded opacities (`Oi`).
    pub opacities: Vec<Color>,
    /// Surface normals.
    pub normals: Vec<Vec3>,
    /// Parametric `u` coordinates in `[0, 1]`.
    pub u_coords: Vec<f32>,
    /// Parametric `v` coordinates in `[0, 1]`.
    pub v_coords: Vec<f32>,
    /// Texture `s` coordinates.
    pub s_coords: Vec<f32>,
    /// Texture `t` coordinates.
    pub t_coords: Vec<f32>,
    /// Attached user-defined primitive variables.
    pub primvars: Vec<PrimVar>,
}

impl MicroGrid {
    /// Allocate a new micropolygon grid with `width * height` vertices.
    pub fn new(width: usize, height: usize) -> Self {
        let count = width * height;
        Self {
            width,
            height,
            positions: vec![Vec3::ZERO; count],
            colors: vec![Color::WHITE; count],
            opacities: vec![Color::WHITE; count],
            normals: vec![Vec3::new(0.0, 0.0, 1.0); count],
            u_coords: vec![0.0; count],
            v_coords: vec![0.0; count],
            s_coords: vec![0.0; count],
            t_coords: vec![0.0; count],
            primvars: Vec::new(),
        }
    }
}

/// Sphere primitive parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphereData {
    /// Sphere radius.
    pub radius: f32,
    /// Minimum Z clip.
    pub zmin: f32,
    /// Maximum Z clip.
    pub zmax: f32,
    /// Minimum sweep angle in degrees.
    pub theta_min: f32,
    /// Maximum sweep angle in degrees.
    pub theta_max: f32,
}

/// Cylinder primitive parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CylinderData {
    /// Cylinder radius.
    pub radius: f32,
    /// Minimum Z.
    pub zmin: f32,
    /// Maximum Z.
    pub zmax: f32,
    /// Sweep angle in degrees.
    pub theta_max: f32,
}

/// Cone primitive parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConeData {
    /// Cone height along +Z.
    pub height: f32,
    /// Base radius at `z = 0`.
    pub radius: f32,
    /// Sweep angle in degrees.
    pub theta_max: f32,
}

/// Paraboloid primitive parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParaboloidData {
    /// Maximum radius at `zmax`.
    pub rmax: f32,
    /// Minimum Z.
    pub zmin: f32,
    /// Maximum Z.
    pub zmax: f32,
    /// Sweep angle in degrees.
    pub theta_max: f32,
}

/// Polygon primitive parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct PolygonData {
    /// Polygon vertices.
    pub vertices: Vec<Vec3>,
    /// Optional per-vertex `(s, t)` texture coordinates (`2 * vertices.len()` floats).
    pub st: Option<Vec<f32>>,
    /// Optional per-vertex normals.
    pub normals: Option<Vec<Vec3>>,
}

/// Bicubic patch parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchBicubicData {
    /// 4x4 control points (`u` varies faster than `v`).
    pub cp: [Vec3; 16],
    /// U basis matrix.
    pub u_basis: Mat4,
    /// V basis matrix.
    pub v_basis: Mat4,
}

/// Bilinear patch parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchBilinearData {
    /// 4 control points: `(0,0), (1,0), (0,1), (1,1)`.
    pub cp: [Vec3; 4],
}

/// Disk primitive parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiskData {
    /// Disk Z height.
    pub height: f32,
    /// Disk outer radius.
    pub radius: f32,
    /// Sweep angle in degrees.
    pub theta_max: f32,
}

/// Torus primitive parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TorusData {
    /// Major radius.
    pub majorradius: f32,
    /// Minor (tube) radius.
    pub minorradius: f32,
    /// Minimum minor angle in degrees.
    pub phimin: f32,
    /// Maximum minor angle in degrees.
    pub phimax: f32,
    /// Major sweep angle in degrees.
    pub theta_max: f32,
}

/// Hyperboloid primitive parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HyperboloidData {
    /// First generating endpoint.
    pub point1: Vec3,
    /// Second generating endpoint.
    pub point2: Vec3,
    /// Sweep angle in degrees.
    pub theta_max: f32,
}

/// Specific geometric primitive payload.
#[derive(Debug, Clone, PartialEq)]
pub enum PrimitiveKind {
    /// Quadric sphere.
    Sphere(SphereData),
    /// Quadric cylinder.
    Cylinder(CylinderData),
    /// Quadric cone.
    Cone(ConeData),
    /// Quadric paraboloid.
    Paraboloid(ParaboloidData),
    /// Arbitrary N-gon or quad/triangle polygon.
    Polygon(PolygonData),
    /// 4x4 bicubic parametric patch.
    PatchBicubic(Box<PatchBicubicData>),
    /// 2x2 bilinear parametric patch.
    PatchBilinear(PatchBilinearData),
    /// Flat disk.
    Disk(DiskData),
    /// Torus.
    Torus(TorusData),
    /// Hyperboloid.
    Hyperboloid(HyperboloidData),
}

/// Generic REYES geometric primitive with parametric `(u, v)` subdomain and primvars.
#[derive(Debug, Clone, PartialEq)]
pub struct Primitive {
    /// Geometric payload.
    pub kind: PrimitiveKind,
    /// Parametric `u` minimum.
    pub u_min: f32,
    /// Parametric `u` maximum.
    pub u_max: f32,
    /// Parametric `v` minimum.
    pub v_min: f32,
    /// Parametric `v` maximum.
    pub v_max: f32,
    /// Attached user-defined primitive variables.
    pub primvars: Vec<PrimVar>,
}

impl Primitive {
    fn from_kind(kind: PrimitiveKind) -> Self {
        Self {
            kind,
            u_min: 0.0,
            u_max: 1.0,
            v_min: 0.0,
            v_max: 1.0,
            primvars: Vec::new(),
        }
    }

    /// Create a sphere primitive.
    pub fn sphere(radius: f32, zmin: f32, zmax: f32, theta_min: f32, theta_max: f32) -> Self {
        Self::from_kind(PrimitiveKind::Sphere(SphereData {
            radius,
            zmin,
            zmax,
            theta_min,
            theta_max,
        }))
    }

    /// Create a cylinder primitive.
    pub fn cylinder(radius: f32, zmin: f32, zmax: f32, theta_max: f32) -> Self {
        Self::from_kind(PrimitiveKind::Cylinder(CylinderData {
            radius,
            zmin,
            zmax,
            theta_max,
        }))
    }

    /// Create a cone primitive.
    pub fn cone(height: f32, radius: f32, theta_max: f32) -> Self {
        Self::from_kind(PrimitiveKind::Cone(ConeData {
            height,
            radius,
            theta_max,
        }))
    }

    /// Create a paraboloid primitive.
    pub fn paraboloid(rmax: f32, zmin: f32, zmax: f32, theta_max: f32) -> Self {
        Self::from_kind(PrimitiveKind::Paraboloid(ParaboloidData {
            rmax,
            zmin,
            zmax,
            theta_max,
        }))
    }

    /// Create a disk primitive.
    pub fn disk(height: f32, radius: f32, theta_max: f32) -> Self {
        Self::from_kind(PrimitiveKind::Disk(DiskData {
            height,
            radius,
            theta_max,
        }))
    }

    /// Create a torus primitive.
    pub fn torus(
        majorradius: f32,
        minorradius: f32,
        phimin: f32,
        phimax: f32,
        theta_max: f32,
    ) -> Self {
        Self::from_kind(PrimitiveKind::Torus(TorusData {
            majorradius,
            minorradius,
            phimin,
            phimax,
            theta_max,
        }))
    }

    /// Create a hyperboloid primitive.
    pub fn hyperboloid(point1: Vec3, point2: Vec3, theta_max: f32) -> Self {
        Self::from_kind(PrimitiveKind::Hyperboloid(HyperboloidData {
            point1,
            point2,
            theta_max,
        }))
    }

    /// Create a polygon primitive.
    pub fn polygon(vertices: Vec<Vec3>) -> Self {
        Self::from_kind(PrimitiveKind::Polygon(PolygonData {
            vertices,
            st: None,
            normals: None,
        }))
    }

    /// Create a bicubic patch primitive.
    pub fn patch_bicubic(cp: [Vec3; 16], u_basis: Mat4, v_basis: Mat4) -> Self {
        Self::from_kind(PrimitiveKind::PatchBicubic(Box::new(PatchBicubicData {
            cp,
            u_basis,
            v_basis,
        })))
    }

    /// Create a bilinear patch primitive.
    pub fn patch_bilinear(cp: [Vec3; 4]) -> Self {
        Self::from_kind(PrimitiveKind::PatchBilinear(PatchBilinearData { cp }))
    }

    /// Calculate object-space axis-aligned bounding box.
    pub fn bound(&self) -> Bounds3 {
        match &self.kind {
            PrimitiveKind::Sphere(s) => Bounds3::new(
                Vec3::new(-s.radius, -s.radius, s.zmin),
                Vec3::new(s.radius, s.radius, s.zmax),
            ),
            PrimitiveKind::Cylinder(c) => Bounds3::new(
                Vec3::new(-c.radius, -c.radius, c.zmin),
                Vec3::new(c.radius, c.radius, c.zmax),
            ),
            PrimitiveKind::Cone(c) => Bounds3::new(
                Vec3::new(-c.radius, -c.radius, 0.0),
                Vec3::new(c.radius, c.radius, c.height),
            ),
            PrimitiveKind::Paraboloid(p) => Bounds3::new(
                Vec3::new(-p.rmax, -p.rmax, p.zmin),
                Vec3::new(p.rmax, p.rmax, p.zmax),
            ),
            PrimitiveKind::Polygon(poly) => bound_points(&poly.vertices),
            PrimitiveKind::PatchBicubic(patch) => bound_points(&patch.cp),
            PrimitiveKind::PatchBilinear(patch) => bound_points(&patch.cp),
            PrimitiveKind::Disk(d) => Bounds3::new(
                Vec3::new(-d.radius, -d.radius, d.height),
                Vec3::new(d.radius, d.radius, d.height),
            ),
            PrimitiveKind::Torus(t) => {
                let ext = t.majorradius + t.minorradius;
                Bounds3::new(
                    Vec3::new(-ext, -ext, -t.minorradius),
                    Vec3::new(ext, ext, t.minorradius),
                )
            }
            PrimitiveKind::Hyperboloid(h) => {
                let r1 = (h.point1.x * h.point1.x + h.point1.y * h.point1.y).sqrt();
                let r2 = (h.point2.x * h.point2.x + h.point2.y * h.point2.y).sqrt();
                let rmax = r1.max(r2);
                Bounds3::new(
                    Vec3::new(-rmax, -rmax, h.point1.z.min(h.point2.z)),
                    Vec3::new(rmax, rmax, h.point1.z.max(h.point2.z)),
                )
            }
        }
    }

    /// Check whether this primitive is small enough to dice directly.
    pub fn diceable(&self) -> bool {
        if let PrimitiveKind::Polygon(poly) = &self.kind
            && poly.vertices.len() > 4
        {
            return false;
        }
        let u_len = self.u_max - self.u_min;
        let v_len = self.v_max - self.v_min;
        u_len * v_len < 0.001
    }

    /// Split primitive into 2 sub-primitives.
    pub fn split(&self) -> Vec<Self> {
        if let PrimitiveKind::Polygon(poly) = &self.kind {
            let n = poly.vertices.len();
            if n > 4 {
                let k = n / 2 + 1;
                let v1 = poly.vertices[..=k].to_vec();
                let mut v2 = Vec::with_capacity(n - k + 1);
                v2.push(poly.vertices[0]);
                v2.extend_from_slice(&poly.vertices[k..]);
                return vec![Self::polygon(v1), Self::polygon(v2)];
            }

            let v0 = poly.vertices[0];
            let v1 = poly.vertices[1];
            let v2 = if n > 2 { poly.vertices[2] } else { v1 };
            let v3 = if n > 3 { poly.vertices[3] } else { v0 };

            let (s0, t0, s1, t1, s2, t2, s3, t3) = if let Some(st) = &poly.st {
                (
                    st[0],
                    st[1],
                    st[2],
                    st[3],
                    if n > 2 { st[4] } else { st[2] },
                    if n > 2 { st[5] } else { st[3] },
                    if n > 3 { st[6] } else { st[0] },
                    if n > 3 { st[7] } else { st[1] },
                )
            } else {
                (0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0)
            };

            let default_n = Vec3::new(0.0, 0.0, 1.0);
            let (n0, n1, n2, n3) = if let Some(norms) = &poly.normals {
                (
                    norms[0],
                    norms[1],
                    if n > 2 { norms[2] } else { norms[1] },
                    if n > 3 { norms[3] } else { norms[0] },
                )
            } else {
                (default_n, default_n, default_n, default_n)
            };

            let u_range = self.u_max - self.u_min;
            let v_range = self.v_max - self.v_min;

            if u_range >= v_range {
                let v01 = v0.lerp(v1, 0.5);
                let v32 = v3.lerp(v2, 0.5);
                let mut c0 = Self::polygon(vec![v0, v01, v32, v3]);
                let mut c1 = Self::polygon(vec![v01, v1, v2, v32]);

                if poly.st.is_some() {
                    let s01 = lerp(s0, s1, 0.5);
                    let t01 = lerp(t0, t1, 0.5);
                    let s32 = lerp(s3, s2, 0.5);
                    let t32 = lerp(t3, t2, 0.5);
                    if let PrimitiveKind::Polygon(p) = &mut c0.kind {
                        p.st = Some(vec![s0, t0, s01, t01, s32, t32, s3, t3]);
                    }
                    if let PrimitiveKind::Polygon(p) = &mut c1.kind {
                        p.st = Some(vec![s01, t01, s1, t1, s2, t2, s32, t32]);
                    }
                }

                if poly.normals.is_some() {
                    let n01 = n0.lerp(n1, 0.5).normalize();
                    let n32 = n3.lerp(n2, 0.5).normalize();
                    if let PrimitiveKind::Polygon(p) = &mut c0.kind {
                        p.normals = Some(vec![n0, n01, n32, n3]);
                    }
                    if let PrimitiveKind::Polygon(p) = &mut c1.kind {
                        p.normals = Some(vec![n01, n1, n2, n32]);
                    }
                }

                let u_mid = (self.u_min + self.u_max) * 0.5;
                c0.u_min = self.u_min;
                c0.u_max = u_mid;
                c1.u_min = u_mid;
                c1.u_max = self.u_max;
                c0.v_min = self.v_min;
                c0.v_max = self.v_max;
                c1.v_min = self.v_min;
                c1.v_max = self.v_max;
                c0.primvars.clone_from(&self.primvars);
                c1.primvars.clone_from(&self.primvars);
                return vec![c0, c1];
            }

            let v03 = v0.lerp(v3, 0.5);
            let v12 = v1.lerp(v2, 0.5);
            let mut c0 = Self::polygon(vec![v0, v1, v12, v03]);
            let mut c1 = Self::polygon(vec![v03, v12, v2, v3]);

            if poly.st.is_some() {
                let s03 = lerp(s0, s3, 0.5);
                let t03 = lerp(t0, t3, 0.5);
                let s12 = lerp(s1, s2, 0.5);
                let t12 = lerp(t1, t2, 0.5);
                if let PrimitiveKind::Polygon(p) = &mut c0.kind {
                    p.st = Some(vec![s0, t0, s1, t1, s12, t12, s03, t03]);
                }
                if let PrimitiveKind::Polygon(p) = &mut c1.kind {
                    p.st = Some(vec![s03, t03, s12, t12, s2, t2, s3, t3]);
                }
            }

            if poly.normals.is_some() {
                let n03 = n0.lerp(n3, 0.5).normalize();
                let n12 = n1.lerp(n2, 0.5).normalize();
                if let PrimitiveKind::Polygon(p) = &mut c0.kind {
                    p.normals = Some(vec![n0, n1, n12, n03]);
                }
                if let PrimitiveKind::Polygon(p) = &mut c1.kind {
                    p.normals = Some(vec![n03, n12, n2, n3]);
                }
            }

            let v_mid = (self.v_min + self.v_max) * 0.5;
            c0.v_min = self.v_min;
            c0.v_max = v_mid;
            c1.v_min = v_mid;
            c1.v_max = self.v_max;
            c0.u_min = self.u_min;
            c0.u_max = self.u_max;
            c1.u_min = self.u_min;
            c1.u_max = self.u_max;
            c0.primvars.clone_from(&self.primvars);
            c1.primvars.clone_from(&self.primvars);
            return vec![c0, c1];
        }

        let u_len = self.u_max - self.u_min;
        let v_len = self.v_max - self.v_min;
        let mut c0 = self.clone();
        let mut c1 = self.clone();
        if u_len >= v_len {
            let u_mid = (self.u_min + self.u_max) * 0.5;
            c0.u_max = u_mid;
            c1.u_min = u_mid;
        } else {
            let v_mid = (self.v_min + self.v_max) * 0.5;
            c0.v_max = v_mid;
            c1.v_min = v_mid;
        }
        vec![c0, c1]
    }

    /// Evaluate a single surface point at parametric coordinates `(u, v)`.
    pub fn eval_point(&self, u: f32, v: f32) -> Vec3 {
        match &self.kind {
            PrimitiveKind::Sphere(s) => {
                let z = s.zmin + v * (s.zmax - s.zmin);
                let theta = (s.theta_min + u * (s.theta_max - s.theta_min)) * (PI / 180.0);
                let r2 = s.radius * s.radius - z * z;
                let r_z = if r2 > 0.0 { r2.sqrt() } else { 0.0 };
                Vec3::new(r_z * theta.cos(), r_z * theta.sin(), z)
            }
            PrimitiveKind::Cylinder(c) => {
                let z = c.zmin + v * (c.zmax - c.zmin);
                let theta = (u * c.theta_max) * (PI / 180.0);
                Vec3::new(c.radius * theta.cos(), c.radius * theta.sin(), z)
            }
            PrimitiveKind::Cone(c) => {
                let z = v * c.height;
                let theta = (u * c.theta_max) * (PI / 180.0);
                let r_z = c.radius * (1.0 - z / c.height);
                Vec3::new(r_z * theta.cos(), r_z * theta.sin(), z)
            }
            PrimitiveKind::Paraboloid(p) => {
                let z = p.zmin + v * (p.zmax - p.zmin);
                let theta = (u * p.theta_max) * (PI / 180.0);
                let r_z = if p.zmax == 0.0 {
                    0.0
                } else {
                    p.rmax * (z / p.zmax).max(0.0).sqrt()
                };
                Vec3::new(r_z * theta.cos(), r_z * theta.sin(), z)
            }
            PrimitiveKind::Polygon(poly) => {
                let u_local = if (self.u_max - self.u_min).abs() < f32::EPSILON {
                    0.0
                } else {
                    (u - self.u_min) / (self.u_max - self.u_min)
                };
                let v_local = if (self.v_max - self.v_min).abs() < f32::EPSILON {
                    0.0
                } else {
                    (v - self.v_min) / (self.v_max - self.v_min)
                };
                let n = poly.vertices.len();
                let v0 = poly.vertices[0];
                let v1 = poly.vertices[1];
                let v2 = if n > 2 { poly.vertices[2] } else { v1 };
                let v3 = if n > 3 { poly.vertices[3] } else { v0 };
                let p0 = v0 * (1.0 - u_local) + v1 * u_local;
                let p1 = v3 * (1.0 - u_local) + v2 * u_local;
                p0 * (1.0 - v_local) + p1 * v_local
            }
            PrimitiveKind::PatchBicubic(patch) => {
                let u_vec = [u * u * u, u * u, u, 1.0];
                let v_vec = [v * v * v, v * v, v, 1.0];
                let mut u_mu = [0.0_f32; 4];
                let mut v_mv = [0.0_f32; 4];
                for i in 0..4 {
                    u_mu[i] = u_vec[0] * patch.u_basis.m[0][i]
                        + u_vec[1] * patch.u_basis.m[1][i]
                        + u_vec[2] * patch.u_basis.m[2][i]
                        + u_vec[3] * patch.u_basis.m[3][i];
                    v_mv[i] = v_vec[0] * patch.v_basis.m[0][i]
                        + v_vec[1] * patch.v_basis.m[1][i]
                        + v_vec[2] * patch.v_basis.m[2][i]
                        + v_vec[3] * patch.v_basis.m[3][i];
                }
                let mut pos = Vec3::ZERO;
                for (j, &vw) in v_mv.iter().enumerate() {
                    for (i, &uw) in u_mu.iter().enumerate() {
                        pos = pos + patch.cp[j * 4 + i] * (uw * vw);
                    }
                }
                pos
            }
            PrimitiveKind::PatchBilinear(patch) => {
                let w0 = (1.0 - u) * (1.0 - v);
                let w1 = u * (1.0 - v);
                let w2 = (1.0 - u) * v;
                let w3 = u * v;
                patch.cp[0] * w0 + patch.cp[1] * w1 + patch.cp[2] * w2 + patch.cp[3] * w3
            }
            PrimitiveKind::Disk(d) => {
                let r = v * d.radius;
                let theta = (u * d.theta_max) * (PI / 180.0);
                Vec3::new(r * theta.cos(), r * theta.sin(), d.height)
            }
            PrimitiveKind::Torus(t) => {
                let theta = (u * t.theta_max) * (PI / 180.0);
                let phi = (t.phimin + v * (t.phimax - t.phimin)) * (PI / 180.0);
                let tube_r = t.majorradius + t.minorradius * phi.cos();
                Vec3::new(
                    tube_r * theta.cos(),
                    tube_r * theta.sin(),
                    t.minorradius * phi.sin(),
                )
            }
            PrimitiveKind::Hyperboloid(h) => {
                let x = h.point1.x + v * (h.point2.x - h.point1.x);
                let y = h.point1.y + v * (h.point2.y - h.point1.y);
                let z = h.point1.z + v * (h.point2.z - h.point1.z);
                let theta = (u * h.theta_max) * (PI / 180.0);
                let cos_t = theta.cos();
                let sin_t = theta.sin();
                Vec3::new(x * cos_t - y * sin_t, x * sin_t + y * cos_t, z)
            }
        }
    }

    fn interpolate_polygon_st(&self, poly: &PolygonData, u: f32, v: f32) -> (f32, f32) {
        let u_local = if (self.u_max - self.u_min).abs() < f32::EPSILON {
            0.0
        } else {
            (u - self.u_min) / (self.u_max - self.u_min)
        };
        let v_local = if (self.v_max - self.v_min).abs() < f32::EPSILON {
            0.0
        } else {
            (v - self.v_min) / (self.v_max - self.v_min)
        };
        let st = poly.st.as_ref().expect("polygon st present");
        let n = poly.vertices.len();
        let (s0, t0) = (st[0], st[1]);
        let (s1, t1) = (st[2], st[3]);
        let (s2, t2) = if n > 2 {
            (st[4], st[5])
        } else {
            (st[2], st[3])
        };
        let (s3, t3) = if n > 3 {
            (st[6], st[7])
        } else {
            (st[0], st[1])
        };
        let s = (1.0 - u_local) * (1.0 - v_local) * s0
            + u_local * (1.0 - v_local) * s1
            + u_local * v_local * s2
            + (1.0 - u_local) * v_local * s3;
        let t = (1.0 - u_local) * (1.0 - v_local) * t0
            + u_local * (1.0 - v_local) * t1
            + u_local * v_local * t2
            + (1.0 - u_local) * v_local * t3;
        (s, t)
    }

    fn interpolate_polygon_normal(&self, poly: &PolygonData, u: f32, v: f32) -> Vec3 {
        let u_local = if (self.u_max - self.u_min).abs() < f32::EPSILON {
            0.0
        } else {
            (u - self.u_min) / (self.u_max - self.u_min)
        };
        let v_local = if (self.v_max - self.v_min).abs() < f32::EPSILON {
            0.0
        } else {
            (v - self.v_min) / (self.v_max - self.v_min)
        };
        let norms = poly.normals.as_ref().expect("polygon normals present");
        let n = poly.vertices.len();
        let n0 = norms[0];
        let n1 = norms[1];
        let n2 = if n > 2 { norms[2] } else { norms[1] };
        let n3 = if n > 3 { norms[3] } else { norms[0] };
        let w00 = (1.0 - u_local) * (1.0 - v_local);
        let w10 = u_local * (1.0 - v_local);
        let w11 = u_local * v_local;
        let w01 = (1.0 - u_local) * v_local;
        (n0 * w00 + n1 * w10 + n2 * w11 + n3 * w01).normalize()
    }

    /// Dice this primitive into `grid` with resolution `u_res x v_res`.
    pub fn dice(&self, u_res: usize, v_res: usize, grid: &mut MicroGrid) {
        const EPS: f32 = 1e-4;
        for j in 0..v_res {
            let v_step = (j as f32) / ((v_res - 1) as f32);
            let v = lerp(self.v_min, self.v_max, v_step);
            for i in 0..u_res {
                let u_step = (i as f32) / ((u_res - 1) as f32);
                let u = lerp(self.u_min, self.u_max, u_step);

                let pos = self.eval_point(u, v);

                let norm = if let PrimitiveKind::Polygon(poly) = &self.kind
                    && poly.normals.is_some()
                {
                    self.interpolate_polygon_normal(poly, u, v)
                } else if matches!(self.kind, PrimitiveKind::Disk(_)) {
                    Vec3::new(0.0, 0.0, 1.0)
                } else {
                    let p_u = self.eval_point(u + EPS, v);
                    let p_v = self.eval_point(u, v + EPS);
                    let dpdu = (p_u - pos) / EPS;
                    let dpdv = (p_v - pos) / EPS;
                    let cross = dpdu.cross(dpdv);
                    if cross.length_sq() < 1e-8 {
                        match &self.kind {
                            PrimitiveKind::Sphere(_) => pos.normalize(),
                            PrimitiveKind::Cylinder(_) | PrimitiveKind::Cone(_) => {
                                Vec3::new(pos.x, pos.y, 0.0).normalize()
                            }
                            PrimitiveKind::Torus(t) => {
                                let theta = (u * t.theta_max) * (PI / 180.0);
                                let center = Vec3::new(
                                    t.majorradius * theta.cos(),
                                    t.majorradius * theta.sin(),
                                    0.0,
                                );
                                (pos - center).normalize()
                            }
                            _ => {
                                let du_sq = dpdu.length_sq();
                                let dv_sq = dpdv.length_sq();
                                if dv_sq > du_sq {
                                    dpdv.normalize()
                                } else if du_sq > 1e-8 {
                                    dpdu.normalize()
                                } else {
                                    Vec3::new(0.0, 0.0, 1.0)
                                }
                            }
                        }
                    } else {
                        cross.normalize()
                    }
                };

                let idx = j * grid.width + i;
                grid.positions[idx] = pos;
                grid.normals[idx] = norm;
                grid.u_coords[idx] = u;
                grid.v_coords[idx] = v;

                if let PrimitiveKind::Polygon(poly) = &self.kind
                    && poly.st.is_some()
                {
                    let (s, t) = self.interpolate_polygon_st(poly, u, v);
                    grid.s_coords[idx] = s;
                    grid.t_coords[idx] = t;
                } else {
                    grid.s_coords[idx] = u;
                    grid.t_coords[idx] = v;
                }

                grid.colors[idx] = Color::WHITE;
            }
        }
    }
}

fn bound_points(pts: &[Vec3]) -> Bounds3 {
    let Some(&first) = pts.first() else {
        return Bounds3::default();
    };
    let mut min = first;
    let mut max = first;
    for &v in &pts[1..] {
        min.x = min.x.min(v.x);
        min.y = min.y.min(v.y);
        min.z = min.z.min(v.z);
        max.x = max.x.max(v.x);
        max.y = max.y.max(v.y);
        max.z = max.z.max(v.z);
    }
    Bounds3::new(min, max)
}
