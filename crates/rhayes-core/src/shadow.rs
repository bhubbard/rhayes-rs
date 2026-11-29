//! Shadow map I/O (`.shd` v2 binary format) and Percentage Closer Filtering (PCF).

use crate::math::{Mat4, Vec3};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

/// Magic number `"RSHD"` (`0x44485352` little-endian).
pub const SHADOW_MAGIC: u32 = 0x4448_5352;
/// Binary shadow map format version.
pub const SHADOW_VERSION: u32 = 2;

static PCF_SEED: AtomicU32 = AtomicU32::new(12345);

#[inline]
fn pcf_random() -> f32 {
    let mut seed = PCF_SEED.load(Ordering::Relaxed);
    loop {
        let next = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
        match PCF_SEED.compare_exchange_weak(seed, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return (next & 0x7fff_ffff) as f32 / (0x7fff_ffff_u32 as f32),
            Err(actual) => seed = actual,
        }
    }
}

/// Errors returned when reading or writing a shadow map.
#[derive(Debug, thiserror::Error)]
pub enum ShadowError {
    /// I/O error.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid magic number.
    #[error("invalid shadow map magic: 0x{0:08x}")]
    InvalidMagic(u32),
    /// Unsupported version number.
    #[error("unsupported shadow map version {0} (expected {SHADOW_VERSION})")]
    UnsupportedVersion(u32),
    /// Invalid dimensions.
    #[error("invalid shadow map dimensions: {0}x{1}")]
    InvalidDimensions(i32, i32),
}

/// Depth-based shadow map storing camera-space `z` in world units.
#[derive(Debug, Clone)]
pub struct ShadowMap {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Near clipping plane.
    pub near_clip: f32,
    /// Far clipping plane.
    pub far_clip: f32,
    /// World-to-light NDC transform (for UV lookup).
    pub world_to_light_ndc: Mat4,
    /// World-to-light camera transform (for z comparison).
    pub world_to_light_camera: Mat4,
    /// Depth buffer (camera-space z in world units).
    pub depths: Vec<f32>,
}

impl ShadowMap {
    /// Create a new shadow map initialized to far depth (`1e30`).
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            near_clip: 0.1,
            far_clip: 1000.0,
            world_to_light_ndc: Mat4::identity(),
            world_to_light_camera: Mat4::identity(),
            depths: vec![1e30; width * height],
        }
    }

    /// Write shadow map to a `.shd` binary file (native/little-endian).
    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), ShadowError> {
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);

        w.write_all(&SHADOW_MAGIC.to_ne_bytes())?;
        w.write_all(&SHADOW_VERSION.to_ne_bytes())?;
        w.write_all(&(self.width as i32).to_ne_bytes())?;
        w.write_all(&(self.height as i32).to_ne_bytes())?;
        w.write_all(&self.near_clip.to_ne_bytes())?;
        w.write_all(&self.far_clip.to_ne_bytes())?;

        for row in &self.world_to_light_ndc.m {
            for &val in row {
                w.write_all(&val.to_ne_bytes())?;
            }
        }
        for row in &self.world_to_light_camera.m {
            for &val in row {
                w.write_all(&val.to_ne_bytes())?;
            }
        }
        for &d in &self.depths {
            w.write_all(&d.to_ne_bytes())?;
        }
        w.flush()?;
        Ok(())
    }

    /// Read a shadow map from a `.shd` binary file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self, ShadowError> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);

        let read_u32 = |r: &mut BufReader<File>| -> Result<u32, ShadowError> {
            let mut b = [0_u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_ne_bytes(b))
        };
        let read_i32 = |r: &mut BufReader<File>| -> Result<i32, ShadowError> {
            let mut b = [0_u8; 4];
            r.read_exact(&mut b)?;
            Ok(i32::from_ne_bytes(b))
        };
        let read_f32 = |r: &mut BufReader<File>| -> Result<f32, ShadowError> {
            let mut b = [0_u8; 4];
            r.read_exact(&mut b)?;
            Ok(f32::from_ne_bytes(b))
        };

        let magic = read_u32(&mut r)?;
        if magic != SHADOW_MAGIC {
            return Err(ShadowError::InvalidMagic(magic));
        }
        let version = read_u32(&mut r)?;
        if version != SHADOW_VERSION {
            return Err(ShadowError::UnsupportedVersion(version));
        }
        let width_i = read_i32(&mut r)?;
        let height_i = read_i32(&mut r)?;
        if width_i <= 0 || height_i <= 0 {
            return Err(ShadowError::InvalidDimensions(width_i, height_i));
        }
        let near_clip = read_f32(&mut r)?;
        let far_clip = read_f32(&mut r)?;

        let mut ndc = Mat4::ZERO;
        for row in &mut ndc.m {
            for cell in row {
                *cell = read_f32(&mut r)?;
            }
        }
        let mut cam = Mat4::ZERO;
        for row in &mut cam.m {
            for cell in row {
                *cell = read_f32(&mut r)?;
            }
        }

        let width = width_i as usize;
        let height = height_i as usize;
        let mut depths = vec![0.0_f32; width * height];
        for d in &mut depths {
            *d = read_f32(&mut r)?;
        }

        Ok(Self {
            width,
            height,
            near_clip,
            far_clip,
            world_to_light_ndc: ndc,
            world_to_light_camera: cam,
            depths,
        })
    }

    /// Check whether `world_pos` lies within this shadow map's frustum.
    pub fn in_frustum(&self, world_pos: Vec3) -> bool {
        let light_ndc = self.world_to_light_ndc.mul_point(world_pos);
        const EPS: f32 = 0.001;
        if light_ndc.x < -1.0 - EPS || light_ndc.x > 1.0 + EPS {
            return false;
        }
        if light_ndc.y < -1.0 - EPS || light_ndc.y > 1.0 + EPS {
            return false;
        }
        let light_cam = self.world_to_light_camera.mul_point(world_pos);
        light_cam.z >= self.near_clip
    }

    /// Percentage Closer Filtering shadow lookup.
    /// Returns `0.0` (fully lit) to `1.0` (fully shadowed).
    pub fn pcf_lookup(
        &self,
        world_pos: Vec3,
        num_samples: i32,
        bias: f32,
        filter_size: f32,
    ) -> f32 {
        if self.depths.is_empty() || num_samples <= 0 {
            return 0.0;
        }

        let light_ndc = self.world_to_light_ndc.mul_point(world_pos);
        let light_cam = self.world_to_light_camera.mul_point(world_pos);

        if light_ndc.x < -1.0
            || light_ndc.x > 1.0
            || light_ndc.y < -1.0
            || light_ndc.y > 1.0
            || light_cam.z < self.near_clip
        {
            return 0.0;
        }

        let u = (light_ndc.x + 1.0) * 0.5;
        let v = (1.0 - light_ndc.y) * 0.5;
        let surface_z = light_cam.z;

        let filter_u = filter_size / (self.width as f32);
        let filter_v = filter_size / (self.height as f32);

        let grid_size = ((num_samples as f32).sqrt() as i32).max(1);
        let cell_u = filter_u / (grid_size as f32);
        let cell_v = filter_v / (grid_size as f32);

        let mut in_shadow = 0_i32;
        let mut actual_samples = 0_i32;

        for j in 0..grid_size {
            for i in 0..grid_size {
                let jitter_u = pcf_random();
                let jitter_v = pcf_random();

                let sample_u = u + ((i as f32) - (grid_size as f32) * 0.5 + jitter_u) * cell_u;
                let sample_v = v + ((j as f32) - (grid_size as f32) * 0.5 + jitter_v) * cell_v;

                if !(0.0..1.0).contains(&sample_u) || !(0.0..1.0).contains(&sample_v) {
                    continue;
                }

                let px = ((sample_u * self.width as f32) as usize).min(self.width - 1);
                let py = ((sample_v * self.height as f32) as usize).min(self.height - 1);
                let shadow_z = self.depths[py * self.width + px];

                let sample_bias = bias * (0.5 + pcf_random());
                if surface_z > shadow_z + sample_bias {
                    in_shadow += 1;
                }
                actual_samples += 1;
            }
        }

        if actual_samples == 0 {
            0.0
        } else {
            (in_shadow as f32) / (actual_samples as f32)
        }
    }
}
