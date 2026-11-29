//! Framebuffer image storage and multi-format output (PNG, JPEG, BMP, TGA, PPM).

use crate::color::Color;
use image::{ImageBuffer, Rgb, Rgba};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Errors returned when saving an image.
#[derive(Debug, thiserror::Error)]
pub enum ImageError {
    /// I/O error opening or writing the file.
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    /// Image encoding error.
    #[error("image encoding error: {0}")]
    Encode(#[from] image::ImageError),
    /// Invalid channel count (must be 3 or 4).
    #[error("invalid channel count {0} (expected 3 or 4)")]
    InvalidChannels(u8),
}

/// 2D framebuffer holding premultiplied RGB colors (`Ci`) and 3-channel opacities (`Oi`).
#[derive(Debug, Clone)]
pub struct Image {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Premultiplied RGB color per pixel (row-major).
    pub pixels: Vec<Color>,
    /// RGB opacity per pixel (row-major).
    pub opacities: Vec<Color>,
}

#[inline]
fn to_byte(v: f32) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    (clamped.powf(1.0 / 2.2) * 255.0) as u8
}

impl Image {
    /// Create a new black, fully transparent image of `width` x `height`.
    pub fn new(width: usize, height: usize) -> Self {
        let count = width * height;
        Self {
            width,
            height,
            pixels: vec![Color::BLACK; count],
            opacities: vec![Color::BLACK; count],
        }
    }

    /// Clear pixels and opacities to black/transparent.
    pub fn clear(&mut self) {
        self.pixels.fill(Color::BLACK);
        self.opacities.fill(Color::BLACK);
    }

    /// Set RGB color of pixel `(x, y)` if in bounds.
    #[inline]
    pub fn set_pixel(&mut self, x: usize, y: usize, color: Color) {
        if x < self.width && y < self.height {
            self.pixels[y * self.width + x] = color;
        }
    }

    /// Set premultiplied color and opacity of pixel `(x, y)` if in bounds.
    #[inline]
    pub fn set_pixel_with_opacity(&mut self, x: usize, y: usize, color: Color, opacity: Color) {
        if x < self.width && y < self.height {
            let idx = y * self.width + x;
            self.pixels[idx] = color;
            self.opacities[idx] = opacity;
        }
    }

    /// Get RGB color of pixel `(x, y)`, or black if out of bounds.
    #[inline]
    pub fn get_pixel(&self, x: usize, y: usize) -> Color {
        if x < self.width && y < self.height {
            self.pixels[y * self.width + x]
        } else {
            Color::BLACK
        }
    }

    /// Prepare straight-alpha RGBA bytes.
    fn prepare_rgba_bytes(&self) -> Vec<u8> {
        let mut data = Vec::with_capacity(self.width * self.height * 4);
        for (&c, &o) in self.pixels.iter().zip(&self.opacities) {
            let alpha = o.luminance_alpha();
            let (r, g, b) = if alpha > 1e-6 {
                (c.r / alpha, c.g / alpha, c.b / alpha)
            } else {
                (0.0, 0.0, 0.0)
            };
            data.push(to_byte(r));
            data.push(to_byte(g));
            data.push(to_byte(b));
            data.push(to_byte(alpha));
        }
        data
    }

    /// Prepare RGB bytes composited over black.
    fn prepare_rgb_bytes(&self) -> Vec<u8> {
        let mut data = Vec::with_capacity(self.width * self.height * 3);
        for (&c, &o) in self.pixels.iter().zip(&self.opacities) {
            let alpha = o.luminance_alpha();
            let (r, g, b) = if alpha > 1e-6 {
                (c.r / alpha, c.g / alpha, c.b / alpha)
            } else {
                (0.0, 0.0, 0.0)
            };
            data.push(to_byte(r * alpha));
            data.push(to_byte(g * alpha));
            data.push(to_byte(b * alpha));
        }
        data
    }

    /// Save the image in ASCII PPM (P3) format.
    pub fn save_ppm(&self, path: impl AsRef<Path>) -> Result<(), ImageError> {
        let path = path.as_ref();
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        writeln!(w, "P3\n{} {}\n255", self.width, self.height)?;
        for y in 0..self.height {
            for x in 0..self.width {
                let c = self.pixels[y * self.width + x];
                write!(w, "{} {} {} ", to_byte(c.r), to_byte(c.g), to_byte(c.b))?;
            }
            writeln!(w)?;
        }
        w.flush()?;
        println!("Saved image to {}", path.display());
        Ok(())
    }

    /// Save the image in PNG format with 3 (RGB) or 4 (RGBA) channels.
    pub fn save_png_channels(
        &self,
        path: impl AsRef<Path>,
        channels: u8,
    ) -> Result<(), ImageError> {
        let path = path.as_ref();
        match channels {
            3 => {
                let bytes = self.prepare_rgb_bytes();
                let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
                    ImageBuffer::from_raw(self.width as u32, self.height as u32, bytes)
                        .expect("buffer size matches width * height * 3");
                img.save_with_format(path, image::ImageFormat::Png)?;
            }
            4 => {
                let bytes = self.prepare_rgba_bytes();
                let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
                    ImageBuffer::from_raw(self.width as u32, self.height as u32, bytes)
                        .expect("buffer size matches width * height * 4");
                img.save_with_format(path, image::ImageFormat::Png)?;
            }
            other => return Err(ImageError::InvalidChannels(other)),
        }
        println!("Saved image to {}", path.display());
        Ok(())
    }

    /// Save the image in PNG format with RGBA channels.
    pub fn save_png(&self, path: impl AsRef<Path>) -> Result<(), ImageError> {
        self.save_png_channels(path, 4)
    }

    /// Save the image choosing format by file extension (`.png`, `.jpg`/`.jpeg`, `.bmp`, `.tga`, `.ppm`).
    pub fn save(&self, path: impl AsRef<Path>, mut channels: u8) -> Result<(), ImageError> {
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let format_supports_alpha = matches!(ext.as_str(), "png" | "tga" | "bmp");
        if channels == 4 && !format_supports_alpha {
            log::warn!(
                "Display mode \"rgba\" requested but output format does not support alpha; saving as RGB: {}",
                path.display()
            );
            channels = 3;
        }

        match ext.as_str() {
            "png" => self.save_png_channels(path, channels),
            "ppm" => self.save_ppm(path),
            "jpg" | "jpeg" => {
                let bytes = self.prepare_rgb_bytes();
                let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
                    ImageBuffer::from_raw(self.width as u32, self.height as u32, bytes)
                        .expect("buffer size matches width * height * 3");
                img.save_with_format(path, image::ImageFormat::Jpeg)?;
                println!("Saved image to {}", path.display());
                Ok(())
            }
            "bmp" => {
                if channels == 4 {
                    let bytes = self.prepare_rgba_bytes();
                    let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
                        ImageBuffer::from_raw(self.width as u32, self.height as u32, bytes)
                            .expect("buffer size matches width * height * 4");
                    img.save_with_format(path, image::ImageFormat::Bmp)?;
                } else {
                    let bytes = self.prepare_rgb_bytes();
                    let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
                        ImageBuffer::from_raw(self.width as u32, self.height as u32, bytes)
                            .expect("buffer size matches width * height * 3");
                    img.save_with_format(path, image::ImageFormat::Bmp)?;
                }
                println!("Saved image to {}", path.display());
                Ok(())
            }
            "tga" => {
                if channels == 4 {
                    let bytes = self.prepare_rgba_bytes();
                    let img: ImageBuffer<Rgba<u8>, Vec<u8>> =
                        ImageBuffer::from_raw(self.width as u32, self.height as u32, bytes)
                            .expect("buffer size matches width * height * 4");
                    img.save_with_format(path, image::ImageFormat::Tga)?;
                } else {
                    let bytes = self.prepare_rgb_bytes();
                    let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
                        ImageBuffer::from_raw(self.width as u32, self.height as u32, bytes)
                            .expect("buffer size matches width * height * 3");
                    img.save_with_format(path, image::ImageFormat::Tga)?;
                }
                println!("Saved image to {}", path.display());
                Ok(())
            }
            _ => {
                log::warn!("Unknown image extension, saving as PNG: {}", path.display());
                self.save_png_channels(path, channels)
            }
        }
    }
}
