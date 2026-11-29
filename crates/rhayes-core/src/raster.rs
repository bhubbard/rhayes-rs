//! Basic Z-buffer micropolygon grid rasterizer.

use crate::color::Color;
use crate::geometry::MicroGrid;
use crate::image::Image;
use crate::math::{EPSILON, Vec3};

/// Simple Z-buffer rasterizer for shaded micropolygon grids.
#[derive(Debug, Clone)]
pub struct Rasterizer {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Output framebuffer image.
    pub image: Image,
    /// Per-pixel Z-buffer.
    pub zbuffer: Vec<f32>,
    /// Clipping window minimum X (inclusive).
    pub clip_min_x: i32,
    /// Clipping window maximum X (inclusive).
    pub clip_max_x: i32,
    /// Clipping window minimum Y (inclusive).
    pub clip_min_y: i32,
    /// Clipping window maximum Y (inclusive).
    pub clip_max_y: i32,
}

#[inline]
fn edge_function(v0: Vec3, v1: Vec3, px: f32, py: f32) -> f32 {
    (px - v0.x) * (v1.y - v0.y) - (py - v0.y) * (v1.x - v0.x)
}

impl Rasterizer {
    /// Create a new rasterizer of `width` x `height`.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            image: Image::new(width, height),
            zbuffer: vec![f32::MAX; width * height],
            clip_min_x: 0,
            clip_max_x: (width as i32) - 1,
            clip_min_y: 0,
            clip_max_y: (height as i32) - 1,
        }
    }

    /// Clear color, opacity, and depth buffers.
    pub fn clear(&mut self) {
        self.image.clear();
        self.zbuffer.fill(f32::MAX);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_micropolygon(
        &mut self,
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        v3: Vec3,
        c0: Color,
        c1: Color,
        c2: Color,
        c3: Color,
        o0: Color,
        o1: Color,
        o2: Color,
        o3: Color,
    ) {
        let min_x = v0.x.min(v1.x).min(v2.x.min(v3.x));
        let min_y = v0.y.min(v1.y).min(v2.y.min(v3.y));
        let max_x = v0.x.max(v1.x).max(v2.x.max(v3.x));
        let max_y = v0.y.max(v1.y).max(v2.y.max(v3.y));

        let x0 = (min_x.floor() as i32).max(self.clip_min_x);
        let y0 = (min_y.floor() as i32).max(self.clip_min_y);
        let x1 = (max_x.ceil() as i32).min(self.clip_max_x);
        let y1 = (max_y.ceil() as i32).min(self.clip_max_y);

        let area1 = edge_function(v0, v1, v3.x, v3.y);
        let area2 = edge_function(v1, v2, v3.x, v3.y);

        for y in y0..=y1 {
            for x in x0..=x1 {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;

                let mut drawn = false;
                if area1.abs() > EPSILON {
                    let mut w0 = edge_function(v1, v3, px, py);
                    let mut w1 = edge_function(v3, v0, px, py);
                    let mut w2 = edge_function(v0, v1, px, py);
                    let inside = if area1 > 0.0 {
                        w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0
                    } else {
                        w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0
                    };
                    if inside {
                        let inv = 1.0 / area1;
                        w0 *= inv;
                        w1 *= inv;
                        w2 *= inv;
                        let z = w0 * v0.z + w1 * v1.z + w2 * v3.z;
                        let idx = (y as usize) * self.width + (x as usize);
                        if z < self.zbuffer[idx] {
                            self.zbuffer[idx] = z;
                            let fc = Color::new(
                                w0 * c0.r + w1 * c1.r + w2 * c3.r,
                                w0 * c0.g + w1 * c1.g + w2 * c3.g,
                                w0 * c0.b + w1 * c1.b + w2 * c3.b,
                            );
                            let fo = Color::new(
                                w0 * o0.r + w1 * o1.r + w2 * o3.r,
                                w0 * o0.g + w1 * o1.g + w2 * o3.g,
                                w0 * o0.b + w1 * o1.b + w2 * o3.b,
                            );
                            self.image
                                .set_pixel_with_opacity(x as usize, y as usize, fc, fo);
                            drawn = true;
                        }
                    }
                }

                if !drawn && area2.abs() > EPSILON {
                    let mut u0 = edge_function(v2, v3, px, py);
                    let mut u1 = edge_function(v3, v1, px, py);
                    let mut u2 = edge_function(v1, v2, px, py);
                    let inside2 = if area2 > 0.0 {
                        u0 >= 0.0 && u1 >= 0.0 && u2 >= 0.0
                    } else {
                        u0 <= 0.0 && u1 <= 0.0 && u2 <= 0.0
                    };
                    if inside2 {
                        let inv = 1.0 / area2;
                        u0 *= inv;
                        u1 *= inv;
                        u2 *= inv;
                        let z = u0 * v1.z + u1 * v2.z + u2 * v3.z;
                        let idx = (y as usize) * self.width + (x as usize);
                        if z < self.zbuffer[idx] {
                            self.zbuffer[idx] = z;
                            let fc = Color::new(
                                u0 * c1.r + u1 * c2.r + u2 * c3.r,
                                u0 * c1.g + u1 * c2.g + u2 * c3.g,
                                u0 * c1.b + u1 * c2.b + u2 * c3.b,
                            );
                            let fo = Color::new(
                                u0 * o1.r + u1 * o2.r + u2 * o3.r,
                                u0 * o1.g + u1 * o2.g + u2 * o3.g,
                                u0 * o1.b + u1 * o2.b + u2 * o3.b,
                            );
                            self.image
                                .set_pixel_with_opacity(x as usize, y as usize, fc, fo);
                        }
                    }
                }
            }
        }
    }

    /// Rasterize all micropolygon quads in `grid`.
    pub fn draw_grid(&mut self, grid: &MicroGrid) {
        if grid.width < 2 || grid.height < 2 {
            return;
        }
        for j in 0..(grid.height - 1) {
            for i in 0..(grid.width - 1) {
                let i00 = j * grid.width + i;
                let i10 = j * grid.width + (i + 1);
                let i01 = (j + 1) * grid.width + i;
                let i11 = (j + 1) * grid.width + (i + 1);
                self.draw_micropolygon(
                    grid.positions[i00],
                    grid.positions[i10],
                    grid.positions[i11],
                    grid.positions[i01],
                    grid.colors[i00],
                    grid.colors[i10],
                    grid.colors[i11],
                    grid.colors[i01],
                    grid.opacities[i00],
                    grid.opacities[i10],
                    grid.opacities[i11],
                    grid.opacities[i01],
                );
            }
        }
    }
}
