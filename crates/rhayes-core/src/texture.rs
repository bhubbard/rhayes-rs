//! Multi-format texture loading, box-filter mipmap pyramid, and bilinear sampling.

use crate::color::Color;
use crate::pfm::{self, PfmError};
use std::path::Path;

/// Errors returned when loading a texture.
#[derive(Debug, thiserror::Error)]
pub enum TextureError {
    /// PFM decode error.
    #[error("PFM load error: {0}")]
    Pfm(#[from] PfmError),
    /// Standard image decode error.
    #[error("image load error: {0}")]
    Image(#[from] image::ImageError),
}

/// Desired channel format when loading a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextureFormat {
    /// Detect channel count from source file.
    #[default]
    Auto,
    /// 1 channel (grayscale).
    Grey,
    /// 3 channels (RGB).
    Rgb,
    /// 4 channels (RGBA).
    Rgba,
}

impl TextureFormat {
    const fn desired_channels(self) -> Option<u32> {
        match self {
            Self::Auto => None,
            Self::Grey => Some(1),
            Self::Rgb => Some(3),
            Self::Rgba => Some(4),
        }
    }
}

/// Single mipmap level.
#[derive(Debug, Clone)]
pub struct MipLevel {
    /// Level width in texels.
    pub width: u32,
    /// Level height in texels.
    pub height: u32,
    /// Row-major float pixel data (`width * height * channels`).
    pub data: Vec<f32>,
}

/// Texture with a complete float mipmap pyramid.
#[derive(Debug, Clone)]
pub struct Texture {
    /// Original base width.
    pub base_width: u32,
    /// Original base height.
    pub base_height: u32,
    /// Number of channels (1, 3, or 4).
    pub channels: u32,
    /// True if loaded from an HDR source (`.hdr`, `.exr`, `.pfm`).
    pub is_hdr: bool,
    /// Mipmap levels (`levels[0]` is base resolution).
    pub levels: Vec<MipLevel>,
}

/// Compute number of mipmap levels for given dimensions.
pub fn mip_count(width: u32, height: u32) -> usize {
    let mut max_dim = width.max(height);
    let mut levels = 1;
    while max_dim > 1 {
        max_dim >>= 1;
        levels += 1;
    }
    levels
}

fn downsample_level(
    src: &[f32],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    channels: u32,
) -> Vec<f32> {
    let ch = channels as usize;
    let mut dst = vec![0.0_f32; (dst_w as usize) * (dst_h as usize) * ch];
    for dy in 0..dst_h {
        for dx in 0..dst_w {
            let sx = dx * 2;
            let sy = dy * 2;
            for c in 0..ch {
                let mut sum = 0.0_f32;
                let mut count = 0_u32;
                for oy in 0..2 {
                    if sy + oy >= src_h {
                        break;
                    }
                    for ox in 0..2 {
                        if sx + ox >= src_w {
                            break;
                        }
                        let src_idx = (((sy + oy) * src_w + (sx + ox)) as usize) * ch + c;
                        sum += src[src_idx];
                        count += 1;
                    }
                }
                let dst_idx = ((dy * dst_w + dx) as usize) * ch + c;
                dst[dst_idx] = sum / (count as f32);
            }
        }
    }
    dst
}

fn convert_channels(src: &[f32], npixels: usize, src_ch: usize, dst_ch: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; npixels * dst_ch];
    for i in 0..npixels {
        for c in 0..dst_ch {
            out[i * dst_ch + c] = if c < src_ch {
                src[i * src_ch + c]
            } else if c == 3 {
                1.0
            } else if src_ch == 1 && c < 3 {
                src[i]
            } else {
                0.0
            };
        }
    }
    out
}

impl Texture {
    /// Load a texture from disk and build its box-filter mipmap pyramid.
    pub fn load(path: impl AsRef<Path>, format: TextureFormat) -> Result<Self, TextureError> {
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let desired = format.desired_channels();
        let (width, height, mut actual_channels, is_hdr, mut fdata) = if ext == "pfm" {
            let pfm_img = pfm::load_pfm(path)?;
            (
                pfm_img.width,
                pfm_img.height,
                pfm_img.channels,
                true,
                pfm_img.data,
            )
        } else {
            let dyn_img = image::open(path)?;
            let is_hdr = matches!(ext.as_str(), "hdr" | "exr");
            let w = dyn_img.width();
            let h = dyn_img.height();
            let (ch, data) = match desired {
                Some(1) => {
                    let gray = dyn_img.to_luma32f();
                    (1, gray.into_raw())
                }
                Some(3) => {
                    let rgb = dyn_img.to_rgb32f();
                    (3, rgb.into_raw())
                }
                Some(4) => {
                    let rgba = dyn_img.to_rgba32f();
                    (4, rgba.into_raw())
                }
                _ => match dyn_img.color() {
                    image::ColorType::L8 | image::ColorType::L16 => {
                        (1, dyn_img.to_luma32f().into_raw())
                    }
                    image::ColorType::Rgb8 | image::ColorType::Rgb16 | image::ColorType::Rgb32F => {
                        (3, dyn_img.to_rgb32f().into_raw())
                    }
                    _ => (4, dyn_img.to_rgba32f().into_raw()),
                },
            };
            (w, h, ch, is_hdr, data)
        };

        if let Some(dch) = desired
            && dch != actual_channels
        {
            fdata = convert_channels(
                &fdata,
                (width as usize) * (height as usize),
                actual_channels as usize,
                dch as usize,
            );
            actual_channels = dch;
        }

        let num_levels = mip_count(width, height);
        let mut levels = Vec::with_capacity(num_levels);
        levels.push(MipLevel {
            width,
            height,
            data: fdata,
        });

        for i in 1..num_levels {
            let prev = &levels[i - 1];
            let lw = (prev.width / 2).max(1);
            let lh = (prev.height / 2).max(1);
            let data =
                downsample_level(&prev.data, prev.width, prev.height, lw, lh, actual_channels);
            levels.push(MipLevel {
                width: lw,
                height: lh,
                data,
            });
        }

        Ok(Self {
            base_width: width,
            base_height: height,
            channels: actual_channels,
            is_hdr,
            levels,
        })
    }

    /// Number of mip levels in the pyramid.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    fn get_texel(&self, level: usize, x: i32, y: i32) -> [f32; 4] {
        let level = level.min(self.levels.len() - 1);
        let mip = &self.levels[level];
        let cx = x.clamp(0, (mip.width as i32) - 1) as u32;
        let cy = y.clamp(0, (mip.height as i32) - 1) as u32;
        let ch = self.channels as usize;
        let idx = ((cy * mip.width + cx) as usize) * ch;
        let mut out = [0.0_f32; 4];
        out[..ch].copy_from_slice(&mip.data[idx..idx + ch]);
        out
    }

    fn sample_bilinear_internal(&self, level: usize, u: f32, v: f32) -> (Color, f32) {
        if self.levels.is_empty() {
            return (Color::BLACK, 1.0);
        }
        let level = level.min(self.levels.len() - 1);
        let mip = &self.levels[level];

        let u = u - u.floor();
        let v = 1.0 - (v - v.floor());

        let fx = u * (mip.width - 1) as f32;
        let fy = v * (mip.height - 1) as f32;

        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let x1 = (x0 + 1).min((mip.width as i32) - 1);
        let y1 = (y0 + 1).min((mip.height as i32) - 1);

        let tx = fx - (x0 as f32);
        let ty = fy - (y0 as f32);

        let c00 = self.get_texel(level, x0, y0);
        let c10 = self.get_texel(level, x1, y0);
        let c01 = self.get_texel(level, x0, y1);
        let c11 = self.get_texel(level, x1, y1);

        let bilerp = |ch: usize| {
            let top = c00[ch] * (1.0 - tx) + c10[ch] * tx;
            let bot = c01[ch] * (1.0 - tx) + c11[ch] * tx;
            top * (1.0 - ty) + bot * ty
        };

        let r = bilerp(0);
        let (g, b) = if self.channels >= 3 {
            (bilerp(1), bilerp(2))
        } else {
            (r, r)
        };
        let alpha = if self.channels == 4 { bilerp(3) } else { 1.0 };

        (Color::new(r, g, b), alpha)
    }

    /// Sample texture with bilinear filtering at a specific mip level.
    pub fn sample_bilinear(&self, level: usize, u: f32, v: f32) -> Color {
        self.sample_bilinear_internal(level, u, v).0
    }

    fn compute_mip_level(&self, du: f32, dv: f32) -> usize {
        let filter_width = du.abs().max(dv.abs());
        let max_dim = (self.base_width as f32).max(self.base_height as f32);
        let texel_coverage = filter_width * max_dim;
        let mip_float = texel_coverage.max(1.0).log2();
        let level = mip_float.floor() as isize;
        level.clamp(0, (self.levels.len() as isize) - 1) as usize
    }

    /// Sample texture with automatic mip level selection from `(du, dv)`.
    pub fn sample(&self, u: f32, v: f32, du: f32, dv: f32) -> Color {
        let level = self.compute_mip_level(du, dv);
        self.sample_bilinear(level, u, v)
    }

    /// Sample texture with automatic mip level selection, returning `(color, alpha)`.
    pub fn sample_with_alpha(&self, u: f32, v: f32, du: f32, dv: f32) -> (Color, f32) {
        let level = self.compute_mip_level(du, dv);
        self.sample_bilinear_internal(level, u, v)
    }
}
