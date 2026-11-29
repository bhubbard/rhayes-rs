//! Core REYES math, noise, image I/O, textures, shadow maps, geometry,
//! rasterization, and built-in shaders.

pub mod color;
pub mod geometry;
pub mod image;
pub mod math;
pub mod noise;
pub mod pfm;
pub mod primvar;
pub mod raster;
pub mod shader;
pub mod shadow;
pub mod teapot;
pub mod texture;

pub use color::Color;
pub use geometry::{MicroGrid, Primitive, PrimitiveKind};
pub use image::Image;
pub use math::{Bounds3, EPSILON, Mat4, Vec2, Vec3, Vec4};
pub use primvar::{PrimVar, PrimVarData, StorageClass, VarType};
pub use raster::Rasterizer;
pub use shadow::ShadowMap;
pub use texture::{Texture, TextureFormat};
